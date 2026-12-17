//! The keyboard and mouse as the game reads them: held / pressed / released sets over the keys and mouse buttons
//! the engine knows ([`ButtonInput`]), the typed-key and mouse messages the window shell writes, and the one
//! `PreUpdate` system ([`InputSystems`]) that folds the frame's messages into the sets.
//!
//! A set keeps one bit per key: `pressed` is the held keys, `just_pressed` / `just_released` the changes the
//! frame's messages made (they are cleared at the start of the next fold, so a press is visible for exactly the
//! frame it was folded in). A key the table does not list is [`KeyCode::Other`], one shared bit; its message
//! still carries the typed character. The logical key ([`Key`]) names only what the text fields match on.
use crate::InitDefault;
use anvil_appcore::{App, Plugin, PreUpdate};
use anvil_ecs::prelude::*;
use anvil_scene::math::Vec2;
use anvil_window::TextBuf;
use core::marker::PhantomData;

pub trait Button: Copy + Send + Sync + 'static {
    const ALL: &'static [Self];
    fn index(self) -> u32;
}

macro_rules! button_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name {
            $($variant),+
        }

        impl Button for $name {
            const ALL: &'static [Self] = &[$(Self::$variant),+];

            fn index(self) -> u32 {
                self as u32
            }
        }
    };
}

button_enum! {
    KeyCode {
        KeyA, KeyB, KeyC, KeyD, KeyE, KeyF, KeyG, KeyH, KeyI, KeyJ, KeyK, KeyL, KeyM,
        KeyN, KeyO, KeyP, KeyQ, KeyR, KeyS, KeyT, KeyU, KeyV, KeyW, KeyX, KeyY, KeyZ,
        Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
        Backquote, Backslash, BracketLeft, BracketRight, Comma, Equal, Minus, Period, Quote,
        Semicolon, Slash,
        AltLeft, AltRight, Backspace, CapsLock, ControlLeft, ControlRight, Enter, SuperLeft,
        SuperRight, ShiftLeft, ShiftRight, Space, Tab,
        Delete, End, Home, Insert, PageDown, PageUp, ArrowDown, ArrowLeft, ArrowRight, ArrowUp,
        NumLock, Numpad0, Numpad1, Numpad2, Numpad3, Numpad4, Numpad5, Numpad6, Numpad7,
        Numpad8, Numpad9, NumpadAdd, NumpadDecimal, NumpadDivide, NumpadEnter, NumpadMultiply,
        NumpadSubtract,
        Escape, PrintScreen, ScrollLock, Pause,
        F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
        Other,
    }
}

button_enum! {
    /// A mouse button. `Mouse6` to `Mouse8` are the platform's further buttons (the engine's DirectInput
    /// buttons 5 to 7, key codes 150 to 152); any other is `Other`.
    MouseButton {
        Left, Right, Middle, Back, Forward, Mouse6, Mouse7, Mouse8, Other,
    }
}

const _: () = assert!(KeyCode::ALL.len() <= 128 && MouseButton::ALL.len() <= 128);

pub struct ButtonInput<T: Button> {
    pressed: u128,
    just_pressed: u128,
    just_released: u128,
    kind: PhantomData<fn() -> T>,
}
impl<T: Button> anvil_ecs::component::Component for ButtonInput<T> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}
impl<T: Button> anvil_ecs::resource::Resource for ButtonInput<T> where
    Self: ::core::marker::Send + ::core::marker::Sync + 'static
{
}

impl<T: Button> Default for ButtonInput<T> {
    fn default() -> Self {
        Self {
            pressed: 0,
            just_pressed: 0,
            just_released: 0,
            kind: PhantomData,
        }
    }
}

impl<T: Button> ButtonInput<T> {
    #[inline]
    fn bit(input: T) -> u128 {
        1 << input.index()
    }

    pub fn press(&mut self, input: T) {
        let bit = Self::bit(input);
        if self.pressed & bit == 0 {
            self.pressed |= bit;
            self.just_pressed |= bit;
        }
    }

    pub fn release(&mut self, input: T) {
        let bit = Self::bit(input);
        if self.pressed & bit != 0 {
            self.pressed &= !bit;
            self.just_released |= bit;
        }
    }

    pub fn release_all(&mut self) {
        self.just_released |= core::mem::take(&mut self.pressed);
    }

    #[inline]
    pub fn pressed(&self, input: T) -> bool {
        self.pressed & Self::bit(input) != 0
    }

    #[inline]
    pub fn just_pressed(&self, input: T) -> bool {
        self.just_pressed & Self::bit(input) != 0
    }

    #[inline]
    pub fn just_released(&self, input: T) -> bool {
        self.just_released & Self::bit(input) != 0
    }

    pub fn any_pressed<const N: usize>(&self, inputs: [T; N]) -> bool {
        inputs.into_iter().any(|input| self.pressed(input))
    }

    pub fn any_just_pressed<const N: usize>(&self, inputs: [T; N]) -> bool {
        inputs.into_iter().any(|input| self.just_pressed(input))
    }

    pub fn any_held(&self) -> bool {
        self.pressed != 0
    }

    pub fn has_just_pressed(&self) -> bool {
        self.just_pressed != 0
    }

    pub fn first_just_pressed(&self) -> Option<T> {
        (self.just_pressed != 0).then(|| T::ALL[self.just_pressed.trailing_zeros() as usize])
    }

    pub fn clear_just_pressed(&mut self, input: T) {
        self.just_pressed &= !Self::bit(input);
    }

    pub fn reset_all(&mut self) {
        self.pressed = 0;
        self.just_pressed = 0;
        self.just_released = 0;
    }

    pub fn reset_except(&mut self, keep: T) {
        let bit = Self::bit(keep);
        self.pressed &= bit;
        self.just_pressed &= bit;
        self.just_released &= bit;
    }

    pub fn clear(&mut self) {
        self.just_pressed = 0;
        self.just_released = 0;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ButtonState {
    Pressed,
    Released,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Character(TextBuf),
    Space,
    Enter,
    Escape,
    Tab,
    Backspace,
    Delete,
    ArrowLeft,
    ArrowRight,
    Home,
    End,
    Unidentified,
}

#[derive(Clone, Copy)]
pub struct KeyboardInput {
    pub key_code: KeyCode,
    pub logical_key: Key,
    pub state: ButtonState,
    pub repeat: bool,
}
anvil_ecs::messages!(KeyboardInput);

#[derive(Clone, Copy)]
pub struct KeyboardFocusLost;
anvil_ecs::messages!(KeyboardFocusLost);

#[derive(Clone, Copy)]
pub struct MouseButtonInput {
    pub button: MouseButton,
    pub state: ButtonState,
}
anvil_ecs::messages!(MouseButtonInput);

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum MouseScrollUnit {
    #[default]
    Line,
    Pixel,
}

#[derive(Clone, Copy)]
pub struct MouseWheel {
    pub unit: MouseScrollUnit,
    pub x: f32,
    pub y: f32,
}
anvil_ecs::messages!(MouseWheel);

#[derive(Clone, Copy)]
pub struct MouseMotion {
    pub delta: Vec2,
}
anvil_ecs::messages!(MouseMotion);

#[derive(Default)]
pub struct AccumulatedMouseMotion {
    pub delta: Vec2,
}
anvil_ecs::resources!(AccumulatedMouseMotion);

#[derive(Default)]
pub struct AccumulatedMouseScroll {
    /// Total of the frame's `MouseScrollUnit::Line` wheel messages.
    pub line_delta: Vec2,
    /// Total of the frame's `MouseScrollUnit::Pixel` wheel messages.
    pub pixel_delta: Vec2,
}
anvil_ecs::resources!(AccumulatedMouseScroll);

/// The system that folds the frame's input messages into the sets, in `PreUpdate`: what reads the sets
/// orders `.after(InputSystems)`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct InputSystems;
anvil_ecs::system_sets!(InputSystems);

pub struct InputPlugin;

impl Plugin for InputPlugin {
    fn build(&self, app: &mut App) {
        app.add_frame_message::<KeyboardInput>();
        app.add_frame_message::<KeyboardFocusLost>();
        app.add_frame_message::<MouseButtonInput>();
        app.add_frame_message::<MouseMotion>();
        app.add_frame_message::<MouseWheel>();
        app.init_default::<ButtonInput<KeyCode>>()
            .init_default::<ButtonInput<MouseButton>>()
            .init_default::<AccumulatedMouseMotion>()
            .init_default::<AccumulatedMouseScroll>()
            .add_systems(PreUpdate, fold_input.in_set(InputSystems));
    }
}

fn fold_input(
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut buttons: ResMut<ButtonInput<MouseButton>>,
    mut motion: ResMut<AccumulatedMouseMotion>,
    mut scroll: ResMut<AccumulatedMouseScroll>,
    mut typed: MessageReader<KeyboardInput>,
    mut clicks: MessageReader<MouseButtonInput>,
    mut moves: MessageReader<MouseMotion>,
    mut wheel: MessageReader<MouseWheel>,
) {
    keys.bypass_change_detection().clear();
    for e in typed.read() {
        match e.state {
            ButtonState::Pressed => keys.press(e.key_code),
            ButtonState::Released => keys.release(e.key_code),
        }
    }
    buttons.bypass_change_detection().clear();
    for e in clicks.read() {
        match e.state {
            ButtonState::Pressed => buttons.press(e.button),
            ButtonState::Released => buttons.release(e.button),
        }
    }
    motion.delta = moves.read().fold(Vec2::ZERO, |sum, e| sum + e.delta);
    let mut line = Vec2::ZERO;
    let mut pixel = Vec2::ZERO;
    for e in wheel.read() {
        match e.unit {
            MouseScrollUnit::Line => line += Vec2::new(e.x, e.y),
            MouseScrollUnit::Pixel => pixel += Vec2::new(e.x, e.y),
        }
    }
    scroll.line_delta = line;
    scroll.pixel_delta = pixel;
}
