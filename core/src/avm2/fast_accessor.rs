//! A narrow execution summary for already-verified accessors.
//! It never stores a returned value: every invocation reads the actual receiver.

use super::activation::Activation;
use super::error::Error;
use super::function::FunctionArgs;
use super::method::{Method, MethodKind};
use super::object::{Object, TObject};
use super::op::Op;
use super::scope::ScopeChain;
use super::traits::TraitKind;
use super::value::Value;

#[derive(Clone, Copy, gc_arena::Collect)]
#[collect(require_static)]
pub(super) enum Plan {
    Slot(usize),
    Forward { slot: usize, dispatch: usize },
    OwnProperty { slot: usize, dispatch: usize },
    IntLookup,
    NonZero { dispatch: usize },
}

pub(super) fn classify(method: Method<'_>, code: &[Op<'_>], no_exceptions: bool) -> Option<Plan> {
    if !no_exceptions
        || method.is_variadic()
        || method.needs_arguments_object()
        || method.sets_dxns()
        || method.is_interpreted()
    {
        return None;
    }
    let class = method.bound_class()?;
    // Only the verifier can emit CallMethod. An arbitrary method with the
    // same shape must still pass the playerglobal identity check at runtime.
    let plan = match code {
        [
            Op::GetLocal { index: 0 },
            Op::GetSlot { index: slot },
            Op::GetLocal { index: 1 },
            Op::CallMethod {
                index: dispatch,
                num_args: 1,
                push_return_value: true,
            },
            Op::IfFalse { offset: 10 },
            Op::GetLocal { index: 0 },
            Op::GetSlot { index: other },
            Op::GetLocal { index: 1 },
            Op::GetPropertyFast { multiname },
            Op::ReturnValue { return_type: None },
            Op::PushNull,
            Op::ReturnValue { return_type: None },
        ] if slot == other
            && method.signature().len() == 1
            && multiname.has_lazy_name()
            && !multiname.has_lazy_ns()
            && multiname.valid_dynamic_name() =>
        {
            Plan::OwnProperty {
                slot: *slot,
                dispatch: *dispatch,
            }
        }
        [
            Op::GetLocal { index: 0 },
            Op::GetSlot { index },
            Op::ReturnValue { return_type: None },
        ] => Plan::Slot(*index),
        [
            Op::GetLocal { index: 0 },
            Op::GetSlot { index: slot },
            Op::CallMethod {
                index: dispatch,
                num_args: 0,
                push_return_value: true,
            },
            Op::ReturnValue { return_type: None },
        ] => Plan::Forward {
            slot: *slot,
            dispatch: *dispatch,
        },
        [
            Op::GetScriptGlobals { .. },
            Op::GetLocal { index: 0 },
            Op::GetOuterScope { .. },
            Op::GetSlot { .. },
            Op::CallMethod {
                num_args: 1,
                push_return_value: true,
                ..
            },
            Op::CoerceISwapPop,
            Op::ReturnValue { return_type: None },
        ] => Plan::IntLookup,
        [
            Op::GetLocal { index: 1 },
            Op::CallMethod {
                index: dispatch,
                num_args: 0,
                push_return_value: true,
            },
            Op::PushInt { value: 0 },
            Op::Equals,
            Op::IfFalse { offset: 7 },
            Op::PushFalse,
            Op::ReturnValue { return_type: None },
            Op::PushTrue,
            Op::ReturnValue { return_type: None },
        ] if method.signature().len() == 3 => Plan::NonZero {
            dispatch: *dispatch,
        },
        _ => return None,
    };
    let getter = matches!(plan, Plan::Slot(_) | Plan::Forward { .. } | Plan::IntLookup);
    if getter {
        if !method.signature().is_empty() {
            return None;
        }
        let declared = class.traits().iter().any(|entry| {
            matches!(entry.kind(), TraitKind::Getter { method: getter, .. } if *getter == method)
        });
        if !declared {
            return None;
        }
    }
    #[cfg(feature = "lifecycle_counts")]
    ruffle_render::profile::lifecycle::add(
        ruffle_render::profile::lifecycle::Count::FastAccessorCandidate,
        1,
    );
    Some(plan)
}

/// Guard the actual dispatch on every call. Never evaluate a cold method,
/// run an initializer, coerce an object, or use a bound closure speculatively.
fn verified<'a, 'gc>(
    method: &'a Method<'gc>,
) -> Option<&'a super::verify::VerifiedMethodInfo<'gc>> {
    match method.method_kind() {
        MethodKind::Bytecode { verified_info } => verified_info.get(),
        _ => None,
    }
}

fn resolve<'gc>(
    obj: Object<'gc>,
    dispatch: usize,
) -> Option<&'gc super::vtable::ClassBoundMethod<'gc>> {
    if obj.get_bound_method(dispatch).is_some() {
        return None;
    }
    obj.vtable().get_full_method(dispatch)
}

struct Cost {
    slots: usize,
    checks: u32,
}

impl Cost {
    fn enter(&mut self, method: Method<'_>) -> Option<()> {
        let body = method.body()?;
        self.slots = self
            .slots
            .checked_add(body.max_stack as usize + body.num_locals as usize)?;
        self.checks += 1;
        Some(())
    }
}

// Keep composition finite: predicate -> integer getter -> dynamic lookup;
// forwarding getter -> fixed slot. No target can recurse into its caller.
fn read<'gc>(
    method: Method<'gc>,
    scope: ScopeChain<'gc>,
    object: Object<'gc>,
    args: FunctionArgs<'_, 'gc>,
    plan: Plan,
    cost: &mut Cost,
) -> Option<Value<'gc>> {
    cost.enter(method)?;
    if args.len() != method.signature().len() {
        return None;
    }
    match plan {
        Plan::Slot(slot) => Some(object.get_slot(slot)),
        Plan::Forward { slot, dispatch } => {
            let child = object.get_slot(slot).as_object()?;
            let target = resolve(child, dispatch)?.method;
            let Plan::Slot(index) = verified(&target)?.fast_accessor? else {
                return None;
            };
            cost.enter(target)?;
            Some(child.get_slot(index))
        }
        Plan::OwnProperty { slot, dispatch } => {
            let Value::String(key) = args.get_at(0) else {
                return None;
            };
            if let Some(ty) = method.resolved_params_if_ready()?[0].param_type
                && !ty.is_builtin_string()
                && !ty.is_builtin_object()
            {
                return None;
            }
            let Value::Object(fields @ Object::ScriptObject(_)) = object.get_slot(slot) else {
                return None;
            };
            if !fields.instance_class().is_builtin_object() {
                return None;
            }
            let target = resolve(fields, dispatch)?.method;
            if !matches!(target.method_kind(), MethodKind::Native { leaf: true, .. })
                || target.abc_method_index() as usize != super::globals::OWN_PROPERTY
                || target.resolved_params_if_ready()?.len() != 1
            {
                return None;
            }
            let Op::GetPropertyFast { multiname } = &verified(&method)?.parsed_code.as_slice()[8]
            else {
                unreachable!()
            };
            if fields.has_trait(&multiname.with_runtime_name(key)) {
                return None;
            }
            cost.slots += 1; // hasOwnProperty argument
            cost.checks += 1; // IfFalse
            // An own dynamic hit proves both operations, with no prototype lookup.
            fields.get_dynamic_property(key)
        }
        Plan::IntLookup => {
            let [
                Op::GetScriptGlobals { script },
                _,
                Op::GetOuterScope { index: outer },
                Op::GetSlot { index: slot },
                Op::CallMethod {
                    index: dispatch, ..
                },
                ..,
            ] = verified(&method)?.parsed_code.as_slice()
            else {
                unreachable!()
            };
            if !script.globals_initialized() {
                return None;
            }
            let key = scope.get(*outer)?.values().as_object()?.get_slot(*slot);
            let lookup = resolve(object, *dispatch)?;
            let plan = verified(&lookup.method)?.fast_accessor?;
            if !matches!(plan, Plan::OwnProperty { .. }) {
                return None;
            }
            // For an integer value the coercion is identity. Numeric strings,
            // ToPrimitive hooks and missing fields stay on the VM path.
            let value = read(
                lookup.method,
                lookup.scope(),
                object,
                FunctionArgs::from_slice(&[key]),
                plan,
                cost,
            )?;
            matches!(value, Value::Integer(_)).then_some(value)
        }
        Plan::NonZero { dispatch } => {
            let child = args.get_at(0).as_object()?;
            // Even unused (index, collection) arguments must be type-correct.
            if !matches!(args.get_at(1), Value::Integer(_))
                || args.get_at(2).as_object().is_none()
                || method
                    .resolved_params_if_ready()?
                    .iter()
                    .enumerate()
                    .any(|(i, p)| {
                        p.param_type
                            .is_some_and(|ty| !args.get_at(i).is_of_type(ty))
                    })
            {
                return None;
            }
            let getter = resolve(child, dispatch)?;
            let plan = verified(&getter.method)?.fast_accessor?;
            if !matches!(plan, Plan::Slot(_) | Plan::IntLookup) {
                return None;
            }
            let Value::Integer(v) = read(
                getter.method,
                getter.scope(),
                child,
                FunctionArgs::empty(),
                plan,
                cost,
            )?
            else {
                return None;
            };
            cost.checks += 1; // IfFalse
            Some(Value::Bool(v != 0))
        }
    }
}

pub(super) fn try_exec<'gc>(
    method: Method<'gc>,
    scope: ScopeChain<'gc>,
    receiver: Value<'gc>,
    arguments: FunctionArgs<'_, 'gc>,
    activation: &mut Activation<'_, 'gc>,
) -> Option<Result<Value<'gc>, Error<'gc>>> {
    if cfg!(any(feature = "avm_debug", feature = "tracy_avm")) {
        return None;
    }
    let plan = verified(&method)?.fast_accessor?;
    let object = receiver.as_object()?;
    if let Some(class) = method.bound_class() {
        assert!(receiver.is_of_type(class));
    }
    let mut cost = Cost {
        slots: 0,
        checks: 0,
    };
    let value = read(method, scope, object, arguments, plan, &mut cost)?;
    // Nothing can observe the elided frames: no callouts, conversion hooks,
    // initialization, errors or timeout checks are allowed on this path.
    if activation.context.renderer_health.check().is_err()
        || !activation.context.avm2.stack.fits_initial(cost.slots)
        || !activation.try_charge_read(cost.checks)
    {
        return None;
    }
    #[cfg(feature = "lifecycle_counts")]
    {
        use ruffle_render::profile::lifecycle::{Count, add};
        add(
            match plan {
                Plan::Slot(_) => Count::FastAccessorHit,
                Plan::Forward { .. } => Count::ForwardGetterHit,
                Plan::OwnProperty { .. } => Count::GuardedLookupHit,
                Plan::IntLookup => Count::NumericAccessorHit,
                Plan::NonZero { .. } => Count::NumericPredicateHit,
            },
            1,
        );
    }
    Some(Ok(value))
}
