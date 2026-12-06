use crate::avm2::object::{Object, WeakObject};
use crate::avm2::value::Value;
use crate::string::AvmString;
use fnv::FnvBuildHasher;
use gc_arena::{Collect, Mutation};
use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use std::cell::Cell;
use std::hash::BuildHasher;

#[derive(Debug, Collect, Copy, Clone)]
#[collect(no_drop)]
pub struct DynamicProperty<V> {
    pub value: V,
    pub enumerable: bool,
}

#[derive(Eq, PartialEq, Hash, Copy, Clone, Collect)]
#[collect(no_drop)]
pub enum DynamicKey<'gc> {
    String(AvmString<'gc>),
    // When the name parses as a non-negative integer, we use that integer as the key
    // See `ScriptObject::get_property_local` and `ScriptObject::set_property_local`.
    // This is observable when iterating over the object keys, as the key
    // can be `number`
    Uint(u32),
    Object(Object<'gc>),
    WeakObject(WeakObject<'gc>),
}

impl<'gc> DynamicKey<'gc> {
    pub fn as_value(self, mc: &Mutation<'gc>) -> Option<Value<'gc>> {
        Some(match self {
            Self::String(name) => Value::String(name),
            Self::Uint(index) => Value::Number(index as f64),
            Self::Object(object) => Value::Object(object),
            Self::WeakObject(key) => Value::Object(key.upgrade(mc)?),
        })
    }
}

/// Computes a map hash without repeating work that is already cached by the
/// key. Dynamic AVM2 property names are immutable strings, so their FNV hash
/// can be reused across every object lookup.
pub trait DynamicMapKey: Eq {
    fn hash_with(&self, hasher: &FnvBuildHasher) -> u64;
}

impl<'gc> DynamicMapKey for DynamicKey<'gc> {
    #[inline]
    fn hash_with(&self, hasher: &FnvBuildHasher) -> u64 {
        match self {
            DynamicKey::String(name) => name.fnv_hash(),
            DynamicKey::Uint(value) => hasher.hash_one(value),
            DynamicKey::Object(object) => hasher.hash_one(object),
            DynamicKey::WeakObject(key) => hasher.hash_one(key),
        }
    }
}

impl DynamicMapKey for &str {
    #[inline]
    fn hash_with(&self, hasher: &FnvBuildHasher) -> u64 {
        hasher.hash_one(self)
    }
}

/// A HashMap designed for dynamic properties on an object.
///
/// Uses `HashTable` directly to expose stable bucket indices, which are
/// needed for correct iteration when entries are added or removed mid-iteration.
#[derive(Debug, Clone, Collect)]
#[collect(no_drop)]
pub struct DynamicMap<K, V>(Option<Box<PropertyTable<K, V>>>);

#[derive(Debug, Clone, Collect)]
#[collect(no_drop)]
struct PropertyTable<K, V> {
    table: HashTable<(K, DynamicProperty<V>)>,
    #[collect(require_static)]
    hasher: FnvBuildHasher,
    // The last index that was given back to flash
    #[collect(require_static)]
    public_index: Cell<usize>,
    // The actual bucket index that represents where an item is in the table
    #[collect(require_static)]
    real_index: Cell<usize>,
}

impl<V> DynamicMap<DynamicKey<'_>, V> {
    pub fn prune_dropped_weak_keys(&mut self) {
        if let Some(storage) = &mut self.0 {
            storage
                .table
                .retain(|(key, _)| !matches!(key, DynamicKey::WeakObject(w) if w.is_dropped()));
            // An empty weak dictionary can outlive all of its keys. Keep the
            // indices of a partially occupied table stable during enumeration.
            if storage.table.is_empty() {
                self.0 = None;
            }
        }
    }
}

impl<K: DynamicMapKey, V> Default for DynamicMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: DynamicMapKey, V> DynamicMap<K, V> {
    pub fn new() -> Self {
        Self(None)
    }

    pub fn get(&self, key: &K) -> Option<&DynamicProperty<V>> {
        let storage = self.0.as_ref()?;
        storage
            .table
            .find(key.hash_with(&storage.hasher), |(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.get(key).is_some()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &DynamicProperty<V>)> {
        self.0
            .iter()
            .flat_map(|storage| storage.table.iter())
            .map(|(k, v)| (k, v))
    }

    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.iter().map(|(k, _)| k)
    }
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |storage| storage.table.len())
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn next(&self, index: usize) -> Option<usize> {
        self.0.as_ref()?.next(index)
    }
    pub fn pair_at(&self, index: usize) -> Option<&(K, DynamicProperty<V>)> {
        self.0.as_ref()?.pair_at(index)
    }
    pub fn key_at(&self, index: usize) -> Option<&K> {
        self.pair_at(index).map(|(k, _)| k)
    }
    pub fn value_at(&self, index: usize) -> Option<&V> {
        self.pair_at(index).map(|(_, p)| &p.value)
    }

    pub fn insert(&mut self, key: K, value: V) {
        ruffle_memory::MemoryScope::sample_layout("dynamicPropertiesBeforeInsert", self.len());
        self.0
            .get_or_insert_with(|| Box::new(PropertyTable::default()))
            .insert(key, value);
    }
    pub fn remove(&mut self, key: &K) -> Option<DynamicProperty<V>> {
        self.0.as_mut()?.remove(key)
    }
    pub fn set_enumerable(&mut self, key: &K, enumerable: bool) {
        if let Some(storage) = &mut self.0 {
            storage.set_enumerable(key, enumerable);
        }
    }
}

impl<K, V> Default for PropertyTable<K, V> {
    fn default() -> Self {
        Self {
            table: HashTable::new(),
            hasher: FnvBuildHasher::default(),
            public_index: Cell::new(0),
            real_index: Cell::new(0),
        }
    }
}

impl<K: DynamicMapKey, V> PropertyTable<K, V> {
    /// Gets the bucket index from the current public index.
    /// Returns `None` if the index is out of bounds.
    fn public_to_real_index(&self, index: usize) -> Option<usize> {
        let mut count = 0;
        let num_buckets = self.table.num_buckets();

        for i in 0..num_buckets {
            if let Some((_, v)) = self.table.get_bucket(i)
                && v.enumerable
            {
                count += 1;

                if count >= index {
                    return Some(i);
                }
            }
        }

        None
    }

    pub fn insert(&mut self, key: K, new_value: V) {
        let hash = key.hash_with(&self.hasher);
        let hasher = &self.hasher;

        match self
            .table
            .entry(hash, |(k, _)| *k == key, |(k, _)| k.hash_with(hasher))
        {
            Entry::Occupied(mut occupied) => {
                // NOTE: When inserting a new value into an already-occupied entry,
                // the value of the `enumerable` field isn't reset to `true`
                occupied.get_mut().1.value = new_value;
            }
            Entry::Vacant(vacant) => {
                vacant.insert((
                    key,
                    DynamicProperty {
                        value: new_value,
                        enumerable: true,
                    },
                ));
            }
        }
    }

    pub fn remove(&mut self, key: &K) -> Option<DynamicProperty<V>> {
        let hash = key.hash_with(&self.hasher);

        match self.table.find_entry(hash, |(k, _)| k == key) {
            Ok(occupied) => Some(occupied.remove().0.1),
            Err(_) => None,
        }
    }

    // NOTE: Per the docs on `HashTable::find_bucket_index`, bucket indices are
    // "only meaningful as long as the table is not resized and no entries are
    // added or removed". The current implementation uses tombstones and never
    // moves elements, so indices of other entries are preserved on removal in
    // practice, but this is not a guaranteed API contract and should not be
    // relied on long-term.
    // https://docs.rs/hashbrown/0.16.1/hashbrown/struct.HashTable.html#method.find_bucket_index
    pub fn next(&self, index: usize) -> Option<usize> {
        // Start iteration from the beginning
        if index == 0 {
            if let Some(real) = self.public_to_real_index(1) {
                self.real_index.set(real);
                self.public_index.set(1);
                return Some(1);
            } else {
                self.public_index.set(0);
                self.real_index.set(0);
                return None;
            }
        }
        // If the public index is zero than this is the first time this is being enumerated,
        // if index != self.public_index, then we are enumerating twice OR we mutated while enumerating.
        //
        // Regardless of the reason, we just need to sync the supplied index to the real index.
        if self.public_index.get() == 0 || index != self.public_index.get() {
            if let Some(real) = self.public_to_real_index(index) {
                // Pick up where we left off in the iteration
                // See https://github.com/adobe/avmplus/blob/858d034a3bd3a54d9b70909386435cf4aec81d21/core/avmplusHashtable.cpp#L395
                self.real_index.set(real);
                self.public_index.set(index);
            } else {
                self.public_index.set(0);
                self.real_index.set(0);
                return None;
            }
        }

        let real = self.real_index.get() + 1;
        let num_buckets = self.table.num_buckets();

        if !self.table.is_empty() && real < num_buckets {
            for i in real..num_buckets {
                if let Some((_, v)) = self.table.get_bucket(i)
                    && v.enumerable
                {
                    self.real_index.set(i);
                    self.public_index.set(self.public_index.get() + 1);
                    return Some(self.public_index.get());
                }
            }
        }

        None
    }

    pub fn pair_at(&self, index: usize) -> Option<&(K, DynamicProperty<V>)> {
        let real_index = if self.public_index.get() == 0 || self.public_index.get() != index {
            self.public_to_real_index(index)?
        } else {
            self.real_index.get()
        };

        self.table.get_bucket(real_index)
    }

    pub fn set_enumerable(&mut self, key: &K, enumerable: bool) {
        let hash = key.hash_with(&self.hasher);

        if let Some((_, prop)) = self.table.find_mut(hash, |(k, _)| k == key) {
            prop.enumerable = enumerable;
        }
    }
}

#[cfg(test)]
mod tests {

    use super::{DynamicMap, DynamicMapKey};
    use fnv::FnvBuildHasher;

    #[test]
    fn empty_weak_dictionary_releases_its_bucket_allocation() {
        use super::DynamicKey;
        use crate::avm2::object::ScriptObject;
        use crate::tag_utils::SwfMovieData;
        use gc_arena::{DynamicRoot, Gc, Rootable, lock::RefLock};

        let session = crate::PlayerBuilder::new()
            .with_movie(SwfMovieData::empty(10, None))
            .build();
        let mut player = session.lock().unwrap();
        let table: DynamicRoot<Rootable![RefLock<DynamicMap<DynamicKey<'_>, u32>>]> = player
            .mutate_with_update_context(|ctx| {
                let mut map = DynamicMap::new();
                for value in 0..128 {
                    let key = ScriptObject::new_object(ctx);
                    map.insert(DynamicKey::WeakObject(key.downgrade()), value);
                }
                assert!(map.0.as_ref().unwrap().table.capacity() >= 128);
                ctx.dynamic_root
                    .stash(ctx.gc(), Gc::new(ctx.gc(), RefLock::new(map)))
            });
        player.request_full_gc();
        player.update(|_| {});
        player.mutate_with_update_context(|ctx| {
            let table = ctx.dynamic_root.fetch(&table);
            let mut map = table.borrow_mut(ctx.gc());
            map.prune_dropped_weak_keys();
            assert!(map.is_empty());
            assert!(
                map.0.is_none(),
                "the empty weak dictionary kept its hash table"
            );
            map.insert(DynamicKey::Uint(1), 7);
            assert_eq!(map.value_at(map.next(0).unwrap()), Some(&7));
        });
    }

    #[derive(Eq, PartialEq)]
    struct PanicKey;

    impl DynamicMapKey for PanicKey {
        fn hash_with(&self, _hasher: &FnvBuildHasher) -> u64 {
            panic!("empty dynamic maps should not hash lookup keys");
        }
    }

    #[test]
    fn empty_dynamic_storage_uses_only_a_pointer() {
        assert_eq!(size_of::<DynamicMap<&str, i32>>(), size_of::<usize>());
    }

    #[test]
    fn empty_lookup_skips_key_hashing() {
        let map: DynamicMap<PanicKey, i32> = DynamicMap::new();
        assert!(map.get(&PanicKey).is_none());
    }

    #[test]
    fn test_dynamic_map() {
        let mut map: DynamicMap<&'static str, i32> = DynamicMap::new();
        map.insert("a", 0);
        map.insert("b", 0);
        map.insert("c", 0);
        map.insert("d", 0);
        let mut current = 0;
        while let Some(next) = map.next(current) {
            if current == 2 {
                map.insert("e", 0);
                map.insert("f", 0);
            }
            println!("{}", map.key_at(current).unwrap());
            current = next;
        }
        println!("next");
        current = 0;
        while let Some(next) = map.next(current) {
            println!("{}", map.key_at(current).unwrap());
            current = next;
        }
    }
}
