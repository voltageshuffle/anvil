//! The frame counter: frames finished since the app started (0 during the first update), wrapping past
//! `u32::MAX`; compare two readings with `wrapping_sub`.
use anvil_appcore::{App, Last, Plugin};
use anvil_ecs::prelude::*;

#[derive(Resource, Default, Clone, Copy, PartialEq, Eq)]
#[component(clone_behavior = Ignore)]
pub struct FrameCount(pub u32);

pub struct FrameCountPlugin;

impl Plugin for FrameCountPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(FrameCount::default())
            .add_systems(Last, count_frame);
    }
}

fn count_frame(mut frame: ResMut<FrameCount>) {
    frame.0 = frame.0.wrapping_add(1);
}
