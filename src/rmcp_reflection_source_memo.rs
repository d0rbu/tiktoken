// Scratch shared only by waves forked from one admitted tokenizer owner.
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::Rank;

const MIN_RENDERED_BYTES: usize = 16 * 1024;
const SMALL_SLOTS: usize = 512;
const SMALL_BYTES: usize = 256 * 1024;
const LARGE_SLOTS: usize = 16;
const LARGE_BYTES: usize = 8 * 1024 * 1024;
const LARGE_SOURCE_BYTES: usize = 64 * 1024;
const HEADER_BYTES: usize = 24;

#[derive(Clone)]
pub(crate) struct ReflectionSourceMemo {
    directory: PathBuf,
    allowed_special: HashSet<String>,
}

impl ReflectionSourceMemo {
    pub(super) fn reserve(root: &Path, allowed_special: HashSet<String>) -> Option<Self> {
        let directory = root.join("sources");
        fs::create_dir(&directory).ok()?;
        Some(Self { directory, allowed_special })
    }

    pub(super) fn slot(
        &self,
        rendered_bytes: usize,
        text: &str,
        anchors: &[usize],
        allowed_special: &HashSet<&str>,
    ) -> Option<SourceMemoSlot> {
        if rendered_bytes < MIN_RENDERED_BYTES
            || text.len() > LARGE_BYTES
            || self.allowed_special.len() != allowed_special.len()
            || !allowed_special.iter().all(|token| self.allowed_special.contains(*token))
        {
            return None;
        }
        let (tag, slots, capacity) = if text.len() <= LARGE_SOURCE_BYTES {
            ('s', SMALL_SLOTS, SMALL_BYTES)
        } else {
            ('l', LARGE_SLOTS, LARGE_BYTES)
        };
        let mut hash = rustc_hash::FxHasher::default();
        text.hash(&mut hash);
        anchors.hash(&mut hash);
        // Published and in-progress files are each bounded to one per slot.
        // A worker killed mid-write can only disable that unused write slot.
        let slot = hash.finish() as usize % slots;
        Some(SourceMemoSlot {
            path: self.directory.join(format!("{tag}{slot:03x}")),
            capacity,
        })
    }
}

pub(super) struct SourceMemoSlot {
    path: PathBuf,
    capacity: usize,
}

fn header_word(bytes: &[u8], offset: usize) -> Option<usize> {
    let end = offset.checked_add(8)?;
    usize::try_from(u64::from_le_bytes(bytes.get(offset..end)?.try_into().ok()?)).ok()
}

fn payload_bytes(text_bytes: usize, anchors: usize, tokens: usize) -> Option<usize> {
    text_bytes
        .checked_add(anchors.checked_mul(16)?)?
        .checked_add(tokens.checked_mul(4)?)
}

fn decode_payload(
    bytes: &[u8],
    text: &str,
    anchors: &[usize],
    count: usize,
) -> Option<(Vec<Rank>, Vec<usize>)> {
    let anchor_start = text.len();
    if bytes.get(..anchor_start)? != text.as_bytes() {
        return None;
    }
    let anchor_width = 8usize.checked_mul(anchors.len())?;
    let rank_start = anchor_start.checked_add(anchor_width)?;
    let token_start = rank_start.checked_add(anchor_width)?;
    let words = bytes.get(token_start..)?.chunks_exact(4);
    let mut ranks = Vec::with_capacity(anchors.len());
    for (index, &anchor) in anchors.iter().enumerate() {
        if header_word(bytes, anchor_start + index * 8)? != anchor {
            return None;
        }
        let rank = header_word(bytes, rank_start + index * 8)?;
        if rank > count || ranks.last().is_some_and(|&previous| previous > rank) {
            return None;
        }
        ranks.push(rank);
    }
    let tokens = words.map(|word| Rank::from_le_bytes(word.try_into().unwrap())).collect();
    Some((tokens, ranks))
}

impl SourceMemoSlot {
    pub(super) fn get(&self, text: &str, anchors: &[usize]) -> Option<(Vec<Rank>, Vec<usize>)> {
        let mut file = File::open(&self.path).ok()?;
        let mut header = [0; HEADER_BYTES];
        file.read_exact(&mut header).ok()?;
        if header_word(&header, 0)? != text.len() || header_word(&header, 8)? != anchors.len() {
            return None;
        }
        let count = header_word(&header, 16)?;
        let expected = payload_bytes(text.len(), anchors.len(), count)?;
        if expected.checked_add(HEADER_BYTES)? > self.capacity {
            return None;
        }

        let bound = expected + 1;
        let mut buffer = Vec::with_capacity(bound);
        file.take(bound as u64).read_to_end(&mut buffer).ok()?;
        if buffer.len() != expected {
            return None;
        }
        decode_payload(&buffer, text, anchors, count)
    }

    pub(super) fn insert(&self, text: &str, anchors: &[usize], tokens: &[Rank], ranks: &[usize]) {
        let capacity = payload_bytes(text.len(), anchors.len(), tokens.len())
            .and_then(|bytes| bytes.checked_add(HEADER_BYTES));
        let Some(capacity) = capacity.filter(|&width| width <= self.capacity) else {
            return;
        };
        if anchors.len() != ranks.len() {
            return;
        }
        let mut payload = Vec::with_capacity(capacity);
        for width in [text.len(), anchors.len(), tokens.len()] {
            payload.extend_from_slice(&(width as u64).to_le_bytes());
        }
        payload.extend_from_slice(text.as_bytes());
        for &value in anchors.iter().chain(ranks) {
            payload.extend_from_slice(&(value as u64).to_le_bytes());
        }
        for &token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        let pending = self.path.with_extension("pending");
        if let Ok(mut file) = OpenOptions::new().create_new(true).write(true).open(&pending) {
            if file.write_all(&payload).is_err() || fs::rename(&pending, &self.path).is_err() {
                let _ = fs::remove_file(pending);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "rmcp-source-memo-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn namespace_is_exclusive_and_the_allowed_set_must_match() {
        let scratch = Scratch::new();
        let memo = ReflectionSourceMemo::reserve(&scratch.0, HashSet::from(["<A>".to_owned()]))
            .unwrap();
        assert!(ReflectionSourceMemo::reserve(&scratch.0, HashSet::new()).is_none());
        let exact = HashSet::from(["<A>"]);
        assert!(memo.slot(MIN_RENDERED_BYTES - 1, "x", &[0], &exact).is_none());
        assert!(memo.slot(MIN_RENDERED_BYTES, "x", &[0], &HashSet::new()).is_none());
        assert!(memo.slot(MIN_RENDERED_BYTES, "x", &[0], &HashSet::from(["<B>"])).is_none());
        assert!(memo.slot(MIN_RENDERED_BYTES, "x", &[0], &exact).is_some());
    }

    #[test]
    fn collision_and_partial_write_leave_only_the_exact_committed_value() {
        let scratch = Scratch::new();
        let memo = ReflectionSourceMemo::reserve(&scratch.0, HashSet::new()).unwrap();
        let text = "Hello 藍";
        let anchors = [0, 2, text.len()];
        let ranks = [0, 1, 2];
        let slot = memo.slot(MIN_RENDERED_BYTES, text, &anchors, &HashSet::new()).unwrap();
        assert_eq!(slot.get(text, &anchors), None);
        slot.insert(text, &anchors, &[17, Rank::MAX], &ranks);
        assert_eq!(slot.get(text, &anchors), Some((vec![17, Rank::MAX], ranks.into())));
        assert_eq!(slot.get("Hello 濃", &anchors), None);
        assert_eq!(slot.get(text, &[0, 3, text.len()]), None);
        let pending = slot.path.with_extension("pending");
        fs::write(&pending, b"partial").unwrap();
        slot.insert(text, &anchors, &[34, 27], &ranks);
        assert_eq!(slot.get(text, &anchors), Some((vec![17, Rank::MAX], ranks.into())));
        fs::remove_file(pending).unwrap();
        slot.insert(text, &anchors, &[34, 27], &ranks);
        assert_eq!(slot.get(text, &anchors), Some((vec![34, 27], ranks.into())));
    }

    #[test]
    fn wrong_or_incomplete_layout_never_decodes() {
        let scratch = Scratch::new();
        let memo = ReflectionSourceMemo::reserve(&scratch.0, HashSet::new()).unwrap();
        let text = "Hello 藍";
        let anchors = [0, 2, text.len()];
        let ranks = [0, 1, 2];
        let slot = memo.slot(MIN_RENDERED_BYTES, text, &anchors, &HashSet::new()).unwrap();
        slot.insert(text, &anchors, &[17, Rank::MAX], &ranks);
        let original = fs::read(&slot.path).unwrap();

        fs::write(&slot.path, &original[..HEADER_BYTES - 1]).unwrap();
        assert_eq!(slot.get(text, &anchors), None);
        fs::write(&slot.path, &original[..original.len() - 1]).unwrap();
        assert_eq!(slot.get(text, &anchors), None);

        let mut overlong = original.clone();
        overlong.push(0);
        fs::write(&slot.path, &overlong).unwrap();
        assert_eq!(slot.get(text, &anchors), None);

        let mut bogus = original;
        bogus[16..HEADER_BYTES].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&slot.path, &bogus).unwrap();
        assert_eq!(slot.get(text, &anchors), None);
    }

    #[test]
    fn oversize_record_leaves_no_staged_or_published_file() {
        let scratch = Scratch::new();
        let memo = ReflectionSourceMemo::reserve(&scratch.0, HashSet::new()).unwrap();
        let slot = memo.slot(MIN_RENDERED_BYTES, "x", &[0], &HashSet::new()).unwrap();
        slot.insert("x", &[0], &vec![0; SMALL_BYTES / 4], &[0]);
        assert!(!slot.path.exists());
        assert!(!slot.path.with_extension("pending").exists());
    }
}
