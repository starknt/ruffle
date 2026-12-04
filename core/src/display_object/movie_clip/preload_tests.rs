use super::*;
use std::cell::Cell;
use std::time::Instant;

thread_local! {
    static EXPIRE_AT_END: Cell<bool> = const { Cell::new(false) };
}

// Put the real deadline exactly on the innermost End tag, without depending
// on how long this machine takes to parse the preceding tags.
pub(super) fn before_tag(tag: TagCode, limit: &mut ExecutionLimit) {
    if tag == TagCode::End && EXPIRE_AT_END.replace(false) {
        *limit = ExecutionLimit::until(Instant::now());
    }
}

#[test]
fn nested_sprite_deadline_resumes_before_its_next_sibling() {
    fn sprite(id: u16, tags: Vec<swf::Tag<'static>>) -> swf::Tag<'static> {
        swf::Tag::DefineSprite(swf::Sprite {
            id,
            num_frames: 1,
            tags,
        })
    }
    let mut bytes = Vec::new();
    swf::write_swf(
        &swf::Header::default_with_swf_version(7),
        &[
            sprite(1, vec![sprite(2, vec![]), sprite(3, vec![])]),
            sprite(4, vec![]),
            swf::Tag::ShowFrame,
        ],
        &mut bytes,
    )
    .unwrap();
    let movie =
        SwfMovieData::from_data(&bytes, "file:///nested-preload.swf".into(), None, None).unwrap();
    let session = crate::loader::file_loader_fixture()
        .with_movie(movie)
        .build_session();
    session.lock().unwrap().mutate_with_update_context(|uc| {
        let root = uc.stage.root_clip().unwrap().as_movie_clip().unwrap();
        EXPIRE_AT_END.set(true);
        assert!(!root.preload(uc, &mut ExecutionLimit::none()));
        let library = uc.library.library_for_movie(root.movie(), uc.gc()).unwrap();
        assert!(library.character_by_id(2).is_some());
        assert!(
            library.character_by_id(3).is_none(),
            "started the next sprite after the child deadline"
        );
        assert!(library.character_by_id(4).is_none());
        drop(library);
        assert!(root.preload(uc, &mut ExecutionLimit::none()));
        let library = uc.library.library_for_movie(root.movie(), uc.gc()).unwrap();
        assert!((1..=4).all(|id| library.character_by_id(id).is_some()));
    });
}
