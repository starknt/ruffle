use super::*;
use crate::avm2::object::StageObject;
use crate::display_object::{Graphic, MovieClip, TDisplayObject};

fn owned_slot_bytes(object: ScriptObjectWrapper<'_>) -> usize {
    object
        .0
        .slots
        .get()
        .map_or(0, |slots| std::mem::size_of_val(&**slots))
}

#[test]
fn movie_clip_default_boolean_setter_keeps_its_slots_shared() {
    let player = crate::PlayerBuilder::new().build();
    player
        .lock()
        .unwrap()
        .mutate_with_update_context(|context| {
            let mc = context.gc();
            let class = context.avm2.classes().movieclip;
            let clip = MovieClip::new(context.stage.movie(), mc);
            let name = crate::string::AvmString::new_utf8(mc, "needsSoftKeyboard");
            let mut activation = Activation::from_nothing(context);
            let object =
                StageObject::for_display_object_childless(&mut activation, clip.into(), class)
                    .unwrap();
            let value = Value::Object(object.into());
            // This fixture has no versioned root SWF. Resolve both accessors
            // against the built-in namespace where the API 670 trait is visible.
            let property = Multiname::new(activation.avm2().namespaces.public_vm_internal(), name);
            assert!(matches!(
                value.get_property(&property, &mut activation).unwrap(),
                Value::Bool(false)
            ));
            value
                .set_property(&property, Value::Bool(false), &mut activation)
                .unwrap();
            assert_eq!(
                owned_slot_bytes(object.base()),
                0,
                "setting needsSoftKeyboard to its default allocated slots"
            );
            value
                .set_property(&property, Value::Bool(true), &mut activation)
                .unwrap();
            assert!(matches!(
                value.get_property(&property, &mut activation).unwrap(),
                Value::Bool(true)
            ));
            assert_eq!(
                owned_slot_bytes(object.base()),
                class.instance_vtable().slot_count() * size_of::<Value<'_>>()
            );
        });
}

#[test]
fn initialized_shapes_share_fixed_slot_defaults_until_an_instance_changes() {
    let player = crate::PlayerBuilder::new().build();
    player
        .lock()
        .unwrap()
        .mutate_with_update_context(|context| {
            let class = context.avm2.classes().shape;
            let shape = Graphic::empty(context);
            let twin = Graphic::empty(context);
            let mut activation = Activation::from_nothing(context);
            let first =
                StageObject::for_display_object_childless(&mut activation, shape.into(), class)
                    .unwrap()
                    .base();
            let second =
                StageObject::for_display_object_childless(&mut activation, twin.into(), class)
                    .unwrap()
                    .base();
            let defaults = class.instance_vtable();
            let id = defaults
                .slot_table()
                .iter()
                .position(|s| matches!(s.default_value, Value::Null))
                .expect("Shape inherits nullable EventDispatcher slots");
            assert!(matches!(first.get_slot(id), Value::Null));
            first.set_slot(id, Value::Null, activation.gc());
            assert_eq!(
                owned_slot_bytes(first),
                0,
                "an initialized Shape with default slots owns a separate buffer"
            );
            let target = ScriptObject::new_object(activation.context);
            first.set_slot(id, Value::Object(target), activation.gc());
            assert!(
                matches!(first.get_slot(id), Value::Object(stored) if Object::ptr_eq(stored,target))
            );
            assert!(matches!(second.get_slot(id), Value::Null));
            assert_eq!(owned_slot_bytes(second), 0);
            assert_eq!(
                owned_slot_bytes(first),
                defaults.slot_count() * size_of::<Value<'_>>()
            );
        });
}
