use super::*;
use crate::avm2::{Namespace, QName};
use crate::binary_data::BinaryData;
use crate::tag_utils::{SwfMovieData, SwfMovieWeak};
use gc_arena::{Arena, Gc, GcWeak, Rootable};

#[derive(Collect)]
#[collect(no_drop)]
struct Roots<'gc> {
    library: Library<'gc>,
    movie: Option<SwfMovie<'gc>>,
    class: Option<Avm2Class<'gc>>,
    weak_movie: SwfMovieWeak<'gc>,
    weak_symbol: GcWeak<'gc, BinaryData>,
}

fn roots<'gc>(mc: &Mutation<'gc>) -> Roots<'gc> {
    let movie = SwfMovie::new(mc, SwfMovieData::empty(10, None));
    let symbol = Gc::new(
        mc,
        BinaryData::from_swf_tag(movie, &swf::DefineBinaryData { id: 7, data: &[] }),
    );
    let mut library = Library::empty();
    library
        .library_for_movie_mut(movie, mc)
        .register_character(7, Character::BinaryData(symbol));
    Roots {
        library,
        movie: Some(movie),
        class: None,
        weak_movie: movie.downgrade(),
        weak_symbol: Gc::downgrade(symbol),
    }
}

#[test]
fn movie_index_releases_unreachable_library_symbols_after_collection() {
    let mut arena = Arena::<Rootable![Roots<'_>]>::new(roots);
    arena.finish_cycle();
    arena.mutate(|mc, root| {
        let movie = root.movie.unwrap();
        let symbol = root
            .library
            .library_for_movie(movie, mc)
            .unwrap()
            .character_by_id(7);
        assert!(matches!(symbol, Some(Character::BinaryData(_))));
        assert!(root.weak_symbol.upgrade(mc).is_some());
    });
    arena.mutate_root(|_, root| root.movie = None);
    arena.finish_cycle();
    arena.mutate(|mc, root| {
        assert!(
            root.weak_movie.upgrade(mc).is_none(),
            "the global index must not root a movie"
        );
        assert!(
            root.weak_symbol.upgrade(mc).is_none(),
            "its library symbols must be released too"
        );
    });
}

#[test]
fn idle_movie_index_releases_weak_entries_after_the_last_unload() {
    let owner = crate::PlayerBuilder::new()
        .with_movie(SwfMovieData::empty(10, None))
        .build();
    let mut player = owner.lock().unwrap();
    player.mutate_with_update_context(|ctx| {
        let mc = ctx.gc();
        let movie = *ctx.root_swf;
        ctx.library.library_for_movie_mut(movie, mc);
        for _ in 0..128 {
            let transient = SwfMovie::new(mc, SwfMovieData::empty(10, None));
            ctx.library.library_for_movie_mut(transient, mc);
        }
        assert!(ctx.library.movie_libraries.0.len() >= 129);
    });
    for _ in 0..2 {
        player.request_full_gc();
        player.update(|_| {});
    }
    player.mutate_with_update_context(|ctx| {
        assert!(
            ctx.library
                .library_for_movie(*ctx.root_swf, ctx.gc())
                .is_some()
        );
        assert_eq!(
            ctx.library.movie_libraries.0.len(),
            ctx.library.movie_count(),
            "quiet library index kept the weak blocks of already dropped movies"
        );
    });
}

#[test]
fn retained_symbol_class_keeps_its_movie_until_the_class_is_unreachable() {
    let mut arena = Arena::<Rootable![Roots<'_>]>::new(|mc| {
        let mut root = roots(mc);
        let class = Avm2Class::custom_new(
            QName::new(Namespace::any(), AvmString::new_utf8(mc, "RetainedSymbol")),
            None,
            None,
            Box::default(),
            mc,
        );
        root.library
            .avm2_class_registry_mut()
            .set_class_symbol(class, root.movie.unwrap(), 7, mc);
        // SymbolClass is first-wins, both within a movie and across movies.
        root.library
            .avm2_class_registry_mut()
            .set_class_symbol(class, root.movie.unwrap(), 9, mc);
        let other = SwfMovie::new(mc, SwfMovieData::empty(10, None));
        root.library
            .avm2_class_registry_mut()
            .set_class_symbol(class, other, 11, mc);
        root.class = Some(class);
        root.movie = None;
        root
    });
    arena.finish_cycle();
    arena.mutate(|mc, root| {
        let (movie, id) = root
            .library
            .avm2_class_registry()
            .class_symbol(root.class.unwrap())
            .unwrap();
        assert_eq!(id, 7);
        assert!(SwfMovie::ptr_eq(
            &movie,
            &root.weak_movie.upgrade(mc).unwrap()
        ));
        assert!(
            root.library
                .library_for_movie(movie, mc)
                .unwrap()
                .contains_character(7)
        );
        assert!(root.weak_symbol.upgrade(mc).is_some());
    });
    arena.mutate_root(|_, root| root.class = None);
    arena.finish_cycle();
    arena.mutate(|mc, root| {
        assert!(
            root.weak_movie.upgrade(mc).is_none(),
            "the class registry must not root a class/movie cycle"
        );
        assert!(root.weak_symbol.upgrade(mc).is_none());
    });
}

#[test]
fn placed_lossless_bitmaps_materialize_pixels_on_access_and_detach_on_write() {
    use crate::bitmap::{operations, symbol_pixels::tests::renderer};
    use crate::character::{BitmapCharacter, CompressedBitmap};
    use ruffle_memory::{MemoryKind, MemoryManager};
    use std::io::Write;

    let manager = MemoryManager::new(32 << 20);
    let player = manager.player();
    let pixel_bytes = || {
        manager.snapshot().players[0]
            .active
            .get(&MemoryKind::BitmapPixels)
            .copied()
            .unwrap_or(0)
    };
    let width = 128u16;
    let height = 64u16;
    let pixels = usize::from(width) * usize::from(height);
    let mut deflate = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    deflate
        .write_all(&[255, 12, 34, 56].repeat(pixels))
        .unwrap();
    let encoded = deflate.finish().unwrap();
    player.enter(|| {
        gc_arena::arena::rootless_mutate(|mc| {
            let movie = SwfMovie::new(mc, SwfMovieData::empty(10, None));
            let mut library = MovieLibrary::new(movie);
            library.shared_bitmap_placements = true;
            let tag = swf::DefineBitsLossless {
                version: 2,
                id: 7,
                format: swf::BitmapFormat::Rgb32,
                width,
                height,
                data: encoded.into(),
            };
            let character =
                BitmapCharacter::new(movie.symbol_id(7), CompressedBitmap::lossless(&movie, tag));
            assert!(library.register_character(7, Character::Bitmap(Gc::new(mc, character))));
            let copies: Vec<_> = (0..64)
                .map(|_| {
                    library
                        .instantiate_by_id(7, mc)
                        .unwrap()
                        .as_bitmap()
                        .unwrap()
                })
                .collect();
            let mut render = renderer(false);
            assert_eq!(
                pixel_bytes(),
                0,
                "placement alone allocated private pixel planes"
            );
            for bitmap in &copies {
                let data = bitmap.bitmap_data();
                assert_eq!(
                    (bitmap.bitmap_width(), bitmap.bitmap_height()),
                    (width, height)
                );
                assert!(data.transparency());
                assert_eq!(
                    operations::get_pixel32(data, &mut render, 5, 3).unwrap(),
                    0xff0c2238
                );
            }
            assert_eq!(
                pixel_bytes(),
                (pixels * 4) as u64,
                "read-only placements share decoded pixels"
            );
            let a = copies[0].bitmap_data();
            let b = copies[1].bitmap_data();
            operations::set_pixel32(mc, &mut render, a, 5, 3, 0xff987654).unwrap();
            assert_eq!(
                operations::get_pixel32(a, &mut render, 5, 3).unwrap(),
                0xff987654
            );
            assert_eq!(
                operations::get_pixel32(b, &mut render, 5, 3).unwrap(),
                0xff0c2238
            );
            assert_eq!(pixel_bytes(), (pixels * 8) as u64);
            a.dispose(mc);
            assert_eq!(copies[0].bitmap_width(), width);
            assert_eq!(
                operations::get_pixel32(b, &mut render, 5, 3).unwrap(),
                0xff0c2238
            );
            library.shared_bitmap_placements = false;
            let before = pixel_bytes();
            let eager = library.instantiate_by_id(7, mc).unwrap();
            assert_eq!(eager.as_bitmap().unwrap().bitmap_width(), width);
            assert_eq!(pixel_bytes() - before, (pixels * 4) as u64);
        })
    });
}

#[test]
fn placed_gif_uses_the_decoded_frame_dimensions() {
    use crate::character::{BitmapCharacter, CompressedBitmap};
    gc_arena::arena::rootless_mutate(|mc| {
        let movie = SwfMovie::new(mc, SwfMovieData::empty(10, None));
        let mut library = MovieLibrary::new(movie);
        // The logical screen is 3 × 2, but its single image occupies just one pixel.
        let gif = b"GIF89a\x03\0\x02\0\x80\0\0\xff\0\0\0\0\0\x2c\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0\x3b";
        let source = CompressedBitmap::Jpeg {
            data: gif.to_vec().into(),
            alpha: None,
            width: 3,
            height: 2,
        };
        let character = BitmapCharacter::new(movie.symbol_id(8), source);
        library.register_character(8, Character::Bitmap(Gc::new(mc, character)));
        for shared in [false, true] {
            library.shared_bitmap_placements = shared;
            let display = library
                .instantiate_by_id(8, mc)
                .unwrap()
                .as_bitmap()
                .unwrap();
            assert_eq!((display.bitmap_width(), display.bitmap_height()), (1, 1));
        }
    });
}
