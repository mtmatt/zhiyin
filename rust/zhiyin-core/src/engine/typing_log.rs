//! The typing log (`ime_log.jsonl`), off unless the user turned it on. Port of
//! `write_log` and `rotate_log` in `ime/server.py`.

use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

/// Lines at the start of a log that its month is looked for in.
const LINES_TRIED: usize = 10;

pub(super) struct TypingLog {
    path: PathBuf,
    /// The month of the last line written, for which the log was rotated.
    month: Option<String>,
}

impl TypingLog {
    /// Makes the log's folder, if there is none.
    pub(super) fn new(path: PathBuf) -> Self {
        if let Some(Err(error)) = path.parent().map(make_private_folder) {
            eprintln!("no folder for the log: {error}");
        }
        Self { path, month: None }
    }

    /// Append `entry` as one line. An error is only reported: logging must not
    /// stop the typing. The first line of a new month moves the last month's
    /// lines aside.
    pub(super) fn write(&mut self, entry: &Map<String, Value>) {
        // The line's own time decides its month, so it lands in that file.
        let month = entry.get("ts").and_then(month_of);
        if let Some(month) = month.filter(|month| self.month.as_ref() != Some(month)) {
            // Once, even if it fails: never tried again line after line.
            if let Err(error) = rotate(&self.path, &month) {
                eprintln!("log rotation failed: {error}");
            }
            self.month = Some(month);
        }
        if let Err(error) = self.append(entry) {
            eprintln!("log write failed: {error}");
        }
    }

    fn append(&self, entry: &Map<String, Value>) -> io::Result<()> {
        let mut line = serde_json::to_string(entry)?;
        line.push('\n');
        private_file()
            .append(true)
            .create(true)
            .open(&self.path)?
            .write_all(line.as_bytes())
    }
}

/// Options to open a file that, if made, only the user may read.
fn private_file() -> OpenOptions {
    let mut options = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

/// Make `folder`, and those it is in, for only the user to read. One that is
/// there stays as it is.
fn make_private_folder(folder: &Path) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(folder)
}

/// Milliseconds since 1970.
pub(super) fn now_ms() -> i64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    since.map_or(0, |since| since.as_millis() as i64)
}

/// If the log holds another month than `month`, move it to
/// `<name>-<its month>.jsonl` beside it, appending if that exists.
fn rotate(path: &Path, month: &str) -> io::Result<()> {
    let Some(held) = log_month(path).filter(|held| held != month) else {
        return Ok(());
    };
    let mut name = path.file_stem().unwrap_or_default().to_os_string();
    name.push(format!("-{held}"));
    if let Some(extension) = path.extension() {
        name.push(".");
        name.push(extension);
    }
    let archive = path.with_file_name(name);
    if !archive.exists() {
        return fs::rename(path, archive);
    }
    let mut source = File::open(path)?;
    let mut target = OpenOptions::new().read(true).append(true).open(&archive)?;
    if target.seek(SeekFrom::End(0))? > 0 {
        target.seek(SeekFrom::End(-1))?;
        let mut last = [0];
        target.read_exact(&mut last)?;
        if last != *b"\n" {
            target.write_all(b"\n")?; // or its last line and our first would run together
        }
    }
    io::copy(&mut source, &mut target)?;
    fs::remove_file(path)
}

/// The month of the first of the log's first lines that parses.
fn log_month(path: &Path) -> Option<String> {
    let mut lines = BufReader::new(File::open(path).ok()?).split(b'\n');
    lines
        .by_ref()
        .take(LINES_TRIED)
        .map_while(Result::ok)
        .find_map(|line| month_of(serde_json::from_slice::<Value>(&line).ok()?.get("ts")?))
}

/// The local month, as "2026-12", of a time in milliseconds.
fn month_of(ts: &Value) -> Option<String> {
    let seconds = (ts.as_f64()? / 1000.0).floor() as libc::time_t;
    // SAFETY: a `tm` is plain numbers (and a pointer that may be null), which
    // the call fills in from its other argument.
    let time = unsafe {
        let mut time: libc::tm = std::mem::zeroed();
        #[cfg(windows)]
        let is_known = libc::localtime_s(&mut time, &seconds) == 0;
        #[cfg(not(windows))]
        let is_known = !libc::localtime_r(&seconds, &mut time).is_null();
        is_known.then_some(time)?
    };
    let (year, month) = (time.tm_year + 1900, time.tm_mon + 1);
    Some(format!("{year:04}-{month:02}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::small::TempFolder;
    use serde_json::json;

    /// The middle of a month of 2026, whatever the time zone.
    fn middle_of(month: i64) -> i64 {
        const JANUARY: i64 = 1_768_435_200_000;
        const MONTH: i64 = 2_629_800_000;
        JANUARY + (month - 1) * MONTH
    }

    fn entry(month: i64, word: &str) -> Map<String, Value> {
        let entry = json!({"ts": middle_of(month), "word": word});
        entry.as_object().unwrap().clone()
    }

    #[test]
    fn a_new_month_moves_the_last_one_aside() {
        let folder = TempFolder::new("typing_log");
        let path = folder.0.join("ime_log.jsonl");
        let archive = folder.0.join("ime_log-2026-01.jsonl");
        let mut log = TypingLog::new(path.clone());
        log.write(&entry(1, "一"));
        log.write(&entry(1, "二"));
        assert!(!archive.exists());
        log.write(&entry(2, "三"));
        assert_eq!(fs::read_to_string(&archive).unwrap().lines().count(), 2);
        assert!(fs::read_to_string(&path).unwrap().contains("三"));
    }

    #[test]
    fn an_archive_there_is_added_to() {
        let folder = TempFolder::new("typing_log_archive");
        let path = folder.0.join("ime_log.jsonl");
        let archive = folder.0.join("ime_log-2026-01.jsonl");
        fs::write(&archive, "{\"cut\": sho").unwrap();
        let line = serde_json::to_string(&entry(1, "一")).unwrap();
        fs::write(&path, format!("not json\n{line}\n")).unwrap();
        TypingLog::new(path.clone()).write(&entry(2, "二"));
        let kept = fs::read_to_string(&archive).unwrap();
        assert_eq!(kept.lines().count(), 3, "{kept}");
        assert_eq!(fs::read_to_string(&path).unwrap().lines().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn only_the_user_may_read_the_log() {
        use std::os::unix::fs::PermissionsExt;
        let folder = TempFolder::new("typing_log_mode");
        let logs = folder.0.join("logs"); // not there yet
        let path = logs.join("ime_log.jsonl");
        TypingLog::new(path.clone()).write(&entry(1, "一"));
        for made in [&logs, &path] {
            let mode = fs::metadata(made).unwrap().permissions().mode();
            assert_eq!(mode & 0o077, 0, "{}", made.display());
        }
    }

    #[test]
    fn a_log_that_cannot_be_written_is_no_panic() {
        TypingLog::new("/nonexistent/folder/log.jsonl".into()).write(&entry(1, "一"));
    }
}
