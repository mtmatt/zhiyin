//! Panics caught at the engine's boundary: what is said of one is where it
//! happened, never its message, which may quote what the user typed or copied.

use std::cell::{Cell, RefCell};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Once;

thread_local! {
    static CATCHING: Cell<usize> = const { Cell::new(0) };
    static PLACE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Where code panicked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Panicked(pub String);

/// Run `code`; if it panics, return where, and leave stderr alone.
pub fn catch<T>(code: impl FnOnce() -> T) -> Result<T, Panicked> {
    record_places();
    CATCHING.set(CATCHING.get() + 1);
    let result = panic::catch_unwind(AssertUnwindSafe(code));
    CATCHING.set(CATCHING.get() - 1);
    result.map_err(|payload| {
        // A payload may panic when dropped.
        std::mem::forget(payload);
        let place = PLACE.take().unwrap_or_else(|| "an unknown place".into());
        Panicked(format!("panicked at {place}"))
    })
}

/// Have the panic hook note the place of a panic under [`catch`]; any other
/// goes to the hook there was.
fn record_places() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let usual = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            if CATCHING.get() == 0 {
                usual(info);
                return;
            }
            let place = info.location().map(ToString::to_string);
            PLACE.set(place);
        }));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_tells_its_place_and_not_its_message() {
        let caught = catch(|| panic!("the user's secret")).unwrap_err();
        assert!(caught.0.contains("panics.rs"), "{caught:?}");
        assert!(!caught.0.contains("secret"), "{caught:?}");
        assert_eq!(catch(|| 7), Ok(7));
    }

    #[test]
    fn a_catch_within_another_leaves_the_outer_one_working() {
        let caught = catch(|| {
            assert!(catch(|| panic!("inner")).is_err());
            panic!("outer");
        });
        assert!(caught.is_err());
        assert_eq!(CATCHING.get(), 0);
    }
}
