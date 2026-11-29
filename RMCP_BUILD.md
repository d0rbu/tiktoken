## Compact character offsets for named prefix windows

The private buffer entry point applies the existing BPE and Unicode span
projection and returns immutable interleaved start and end coordinates as
native-size, native-endian unsigned integers. The caller owns the bytes
and consumes them in the same process. Token IDs and Python span objects
are omitted from the return value. The existing list API remains available.

The RMCP pilot and fixed 16-pair comparison exercised the matching
staircase planner on 1,990 documents and 20,027 requests. The combined
route ran in 16.13 seconds versus 22.44 seconds geometric mean wall
on the tested host. All published output bytes matched.

## Reuse original token interiors in reflected preparation

The private reflection encoder accepts rendered character coordinates and
lends original token IDs to physical source interiors at independently
admissible cuts. Source edges and feedback fragments still encode
independently. The existing exact pretokenizer admission binds the whitespace
rule. Unsupported patterns, whitespace-bearing allowed specials and
unmatchable source fragments decline the native route so the caller can use
its existing encoding path.

The native result delivers independently owned source and physical token
buffers, original byte ends, and physical token ends. RMCP uses the source
buffer for rank projection and length warnings. Physical packing retains its
own buffer when the source buffer goes out of scope.


## Pack independent fragments into one native token buffer

The private packed-batch method returns a read-only token buffer and the
cumulative token end of each input fragment. Each fragment still gets its own
regex scan and exact allowed-special matching. The append-only output lets the
existing piece memo reuse identical BPE results within the batch. The memo
and merge storage belong to that call. The original batch method still
returns one independent buffer per input.

In the installed RMCP prototype the combined workspace and packed-output
changes reduced paired wall time by about 12% with one or two workers on
1,008 retained prefix-and-suffix documents. Each setting won five of six
matched pairs. All 24 preparations produced identical bytes across 11 files,
and the warning messages matched within each pair.

## Reuse native encoding scratch within a batch

The serial native batch encoder retains its merge workspace and piece lookup
allocation across fragments. The lookup entries clear before each fragment so
they always refer to that fragment's independent token vector. Single-text
and count calls keep their call-local scratch. The tokenizer still visits
fragments in order and reports the first encode error.

Two installed CPU replay sessions prepared 1,008 prefix-and-suffix documents
with 4,854,439 tokens. All 56 preparations produced the same 11 files and
cache-reuse receipt. Warning messages matched in each paired run. The candidate
won 11 of 14 one-worker wall-time pairs. The paired median ratio was 0.915 with
a 95% bootstrap interval of 0.837–0.972. The two-worker paired median was
0.981 with an interval of 0.924–1.063.

## Shared prefix offset projection (`0.14.0+rmcp.132.offsetprefixreuse1`)

The private character-offset prefix encoder reuses only identical token prefixes
inside one admitted exact-decoder call. Each output still owns its token and
span vectors; Python lists remain independently mutable. One operation-local
byte-to-character index and the previous row's byte ends let changed suffixes
retain scalar floor/ceiling spans, including tokens splitting Unicode scalars.
Unsorted/repeated EOFs and shrinking prefixes retain their original results.
Aliased special IDs and every existing unsupported or early-error path keep the
scalar implementation. The original 65,536-byte indexed limit is unchanged.
There is no persistent cache, constructor scan or changed encoding.

A diagnostic over all 11,028 real originals / 180,957 causal views counted
57,989,205 identical adjacent-prefix tokens among 62,921,413 indexed tokens
(92.16%). Counts are not time savings. Separate uninstrumented four-pair
AB/BA/AB/BA comparisons used freshly built original and candidate release wheels,
Rust 1.90.0 and identical x86-64 flags. Complete causal CPU/elapsed medians were
0.940023271 / 0.939748461, with every pair improving. The complete clean-producer
control medians were 0.983249165 / 0.984199636; its maximum CPU ratio was
1.042720985 and an adverse elapsed ratio was 1.198936193. Shared-host variation
is retained rather than pooled or retaken. These are local CPU preparation
measurements, not training or provider throughput.

All 22 fresh children passed; full causal fields and all 30 clean files
(393,135,299 bytes per sample) match. Ten exclusive outputs were removed after
parity. The candidate passed 72 release-mode Rust tests, 122 native Python
contracts and 204 RMCP causal contracts. Three previous distinct candidates
remain rejected at their original performance limits. Final dependency-pinned
RMCP correctness and its complete local gate remain required for adoption.

## Original character-offset projection (`0.14.0+rmcp.121.charoffset1`)

The private `CoreBPE._encode_with_character_offsets(text, allowed_special)`
returns ordinary Python ID and `(start, end)` character-offset lists for the
RMCP owner's admitted complete byte vocabulary and full-input piece pattern.
The existing scalar encoder still produces every token. A monotone UTF-8 scalar
cursor projects each token's first and last bytes: a token splitting a scalar
starts at that scalar and ends after it. Specials retain the caller's admitted
ID/width mapping. Empty input returns two empty lists.

This replaces the consumer's per-row NumPy byte, boundary and list intermediates.
It does not change encoding, matching, allowed-special selection, count-only
calls, model admission or postprocessing. Inputs and allowed specials use the
scalar binding's extraction and encoding-error mapping; allocation failure timing
is not promised identical. No offset cache, worker, alternate causal view or
mutable shared state is added. Unsupported models and surrogate text remain the
RMCP caller's original fallback responsibility.

The separate four-pair real RewardBench2 screen processed all 11,028 originals /
180,957 causal rows. Complete 184-file outputs (393,152,783 bytes per arm) and
warnings matched. Median paired CPU/elapsed ratios were 0.88703/0.78254; every
pair improved. A separate full-public-causal-view control had exact complete
view hashes and CPU/elapsed medians 0.78389/0.78428. Both private builds used
Rust/Cargo 1.90.0, Python 3.12.11 and the same release flags. These are selected
shared-host screen results, not installed RMCP, universal elapsed, GPU or
training throughput qualification. RMCP requires its own installed comparison
and full integrated gate before adoption.

## Grouped direct storage decode candidate

The direct 17-bit decoder now uses the generic storage decoder's existing
byte-aligned groups of eight, writing the same existing int64 destination. Scalar
alignment heads and tails retain the original arithmetic. Buffer exports,
upfront bounds, byte order, alias rejection and GIL behavior are unchanged; no
unsafe pointers, extra metadata, audit or new runtime API is introduced.

This targets the R102 thread-CPU profile: native direct decode including buffer
interop consumed 36.1% of instrumented window CPU and 10.7% of micro CPU. The
previous actual-consumer R101 candidate failed its frozen performance criteria
despite exact 135M-ID parity and pooled gains. That failure remains retained;
this changed native implementation needs its own exact consumer comparison.
The existing property, every-tail/offset, error, alias and export-lifetime tests
remain unchanged. No producer, GPU, diverse-corpus or 500B throughput claim.

# RMCP native owned-buffer batch build

## Direct compact consumer (`0.14.0+rmcp.51.dev0`)

This source combines native main `f390545e` with RMCP's existing `c7ea25c1`
storage/source APIs, then adds the private function
`_unpack_bits17_into(source, start_bit, destination)`. The function writes 17-bit
little-endian IDs directly into an existing contiguous native int64 destination.
It retains the buffer exports and GIL during the call and releases both exports
on success or failure. It does not encode, change the storage format or retain
an intermediate token vector. Existing widths and `TokenStorageDecoder.read`
are unchanged.

Bounds, layout, native byte order and overlapping buffers are checked before
writing. Unsupported buffer exports raise `BufferError`; incompatible layouts
and short windows raise `ValueError`. RMCP retains the existing reader for these
cases and for other storage widths. Readonly input alone does not prove that a
writable output cannot alias it.

The helper and controls are byte-identical to isolated source `c620c59e`.
Its mapped-data CPU comparison with the existing generic decoder improved reads
by 30.1% and CPU micro-batch construction by 10.4%, with all 135,324,160 stored
IDs, EOS positions and document offsets exact. That repeated token-derived
fixture is a consumer component result; it does not establish tokenizer,
complete packing, GPU or 500B-token throughput. An earlier NumPy-cohort timing
screen failed its variability limit and remains failed. This integrated source
requires its own build, API/numerical controls and final RMCP qualification before
adoption.

## Count-only delivery (`0.14.0+rmcp.6`)

The private `CoreBPE.count_tokens(text, allowed_special)` binding returns the
encoded length for complete byte vocabularies. It shares the ordinary encoder's
piece traversal, special-token handling and merge boundaries. Short pieces need
only their merge-boundary count; long pieces retain the existing encoder. Normal
encoding still returns the same IDs and last-piece length. The count operation
does not claim support for incomplete byte vocabularies.

This change follows the existing match-state and buffer-metadata branch at
`b982c3b689b51c72969e0387884b7eee274b4573`; those implementations are unchanged.
Native tests compare counts with encoded IDs across Unicode, special tokens,
small/large-piece boundaries and errors. The generic arbitrary-text roundtrip
test explicitly treats reserved-token spellings as ordinary text, with separate
controls retaining default rejection and explicitly allowed special IDs.

The earlier render prototype used a different native matcher. Its measurements
do not qualify this delivery; source-specific RMCP parity and timing checks are
required before adoption. The historical build and measurement notes below
retain their original source boundaries.

## Original owned-buffer delivery

This source starts at upstream tiktoken 0.14.0, commit
`4e71bbe0c078468e00fefbf94b39849389f346e5`, and extends the delivered RMCP anchored
matcher `a4804e19fb491d12e61bb06bfa635a989c158bbd`. Python distribution
version `0.14.0+rmcp.3` identifies this delivery. The upstream MIT license is
retained.

The Rust sources, Cargo inputs and native tests are byte-identical to the measured
owned-buffer batch candidate, source snapshot
`e15c430714c4ac208f23ff576ffa37c808e9b294`. Only the Python version, wheel-test
dependency declaration and this build note change for delivery. Cargo's package
version remains `0.14.0` so its tested lockfile is preserved.

For the exact frozen byte-level pattern in `src/rmcp_pattern.txt`, the matcher
uses an anchored regular-expression search from the known piece boundary. It
retains noncapturing borrowed spans, the exact whitespace-suffix classification,
full-alternative restart after withholding the final whitespace scalar, match
order, UTF-8 boundaries and each special-delimited segment's end. The matcher
configuration, feature union and 128 per-thread matcher clones are preserved.
Every other pattern uses the original fancy-regex implementation. The public
Python `Encoding` interface, special-token handling and BPE merging are unchanged.

## Earlier anchored-matcher evidence

The experiment used fixed RMCP main
`6b4ae00487812e85d51d2a13f21b28a1d863cce0`, CPython 3.12.11, Linux x86-64 and
eight packing workers. Both native variants were locally built with the same
Rust/compiler and Python frontend settings and experimental version
`0.14.0+rmcp.1`. The comparator was the delivered span source `313a3959`; the
candidate was anchored source `f62df98a`, not a different published wheel.

The A1/C1/C2/A2 complete-command comparison processed 2,924,801,238 IDs per
command. All four outputs matched every byte of the retained 177-file cache
and its complete manifest. Candidate pooled throughput was 37.367546 million
IDs/s versus 34.476792 million for the matched baseline: 8.38% higher throughput.
The two temporal-pair wall-time ratios were 1.081758 and 1.085926; whole-cgroup
CPU per ID was 9.08% lower (candidate/baseline ratio 0.909233). These passed the
predeclared 5% pooled-rate, 3% each-pair and at-most-1.05 CPU-ratio screen.
These are one selected corpus, fixed order and shared-host measurements, not
statistical, cross-platform or full-corpus throughput claims.

Native controls passed 9 baseline and 11 candidate cases. Both arms passed
21,373 model cases and 173 targeted Python tests with identical IDs and packed
bytes. The original outer control wrapper failed only its execution-order versus
sorted-name metadata assertion; that failure is retained, with separate
independent acceptance of the exact passing child results. It is not reported
as a successful wrapper run.

The retained evidence is `packing-native-anchored-main6b4a-20261007-v1`:
`closeout-v1.json`, `comparison-archive-v1/independent-terminal-review-v1.json`
and `independent-correctness-review-v1.json`. Their immutable identities are
recorded in the delivery source receipt outside this repository. These historical
measurements concern the anchored matcher; the owned-buffer batch comparison is
reported separately below.

## Build

The patched distribution requires Python 3.10 or newer because its pinned build
backend no longer supports Python 3.9. RMCP itself uses Python 3.12.

Install Rust through rustup so `rust-toolchain.toml` selects Rust 1.90.0. The
committed Cargo lock is included in source distributions and enforced for every
Cargo command issued by setuptools-rust. The Python build requirements are
pinned in `pyproject.toml`; wheel builds use the release profile.

The cibuildwheel test setup declares NumPy alongside pytest and Hypothesis for
the owned-buffer extension tests. NumPy is a test-only dependency in this delivery;
the package's runtime dependencies are unchanged.

```sh
env SOURCE_DATE_EPOCH=1791355200 RUSTFLAGS= CARGO_ENCODED_RUSTFLAGS= \
  uv build --sdist --python 3.12.11
env SOURCE_DATE_EPOCH=1791355200 RUSTFLAGS= CARGO_ENCODED_RUSTFLAGS= \
  uv build --wheel --python 3.12.11
cargo test --locked --release --lib -- --test-threads=1
```

Source installs require the native compiler toolchain. Generated wheels, build
outputs and local experiment receipts do not belong in Git. Select this
distribution by its full immutable Git commit, rather than a floating branch.
Source and toolchain pinning makes the build inputs explicit; it is not a claim
of byte-identical wheels across build hosts or platforms.

## Serial owned-buffer batch contract and measured screen

This candidate starts at exact delivery `a4804e19fb491d12e61bb06bfa635a989c158bbd`.
It adds only the private native method
`CoreBPE.encode_to_tiktoken_buffers(texts, allowed_special)`. The return is a
Python list of the existing readonly `TiktokenBuffer` owners, one for each input
document, including empty documents. The public Python `Encoding` API remains
unchanged. The comparison used separately identified `0.14.0+rmcp.2` experimental
wheel overlays; this `0.14.0+rmcp.3` delivery retains their candidate implementation.

PyO3 retains each immutable input through `PyBackedStr`; the serial Rust loop
borrows its UTF-8 bytes rather than creating an additional owned `String` per
document. Python's UTF-8 conversion/cache and the vector of Python-backed input
owners still exist. One detached region and one allowed-special conversion feed
the unchanged scalar `CoreBPE::encode` in input order. The first encoding error
stops the loop and uses the scalar binding's `ValueError` message mapping. No
later document is encoded, no partial result is returned, and no retry occurs.
Each output `Vec<Rank>` moves into its own original buffer owner. No texts are
concatenated, and no token-ID lists, worker threads, cache or matcher changes
are introduced.

The private caller must retain whole-frame surrogate preflight and HF fallback,
then form NumPy views and invoke the original warnings only after all native
encodes complete. Batch argument extraction occurs before encoding; buffer
wrapping occurs after all encodes. Resource/allocation failure timing is not
claimed identical to repeated scalar calls. This API itself imposes no batch
size limit; RMCP retains its existing 64-document/1 MiB cuts and oversized
singleton behavior.

The complete native Rust `--lib` suite passed all 16 cases, including three new
controls for scalar parity/boundaries, independent owned vectors and first-error
short-circuiting. Seven Python extension cases in
`tests/test_owned_batch.py` cover actual buffer bytes, readonly/lifetime behavior,
empty inputs and strict text extraction without registry access or downloads.
All seven passed in the candidate's 60-case focused RMCP run; the baseline passed
the 53 common cases. The API and caller contract received independent source review.

The fixed A/B/B/A complete-command screen used CPython 3.12.11 on Linux x86-64,
16 workers per arm, and the same 2,880-shard input containing 1,356,564,136 IDs.
A used RMCP `530bff39b48f176be7b4b27448f601cfb8caac1e` with the retained rebuilt
`a4804e1` native wheel. B combined this native batch API with the reviewed RMCP
bridge, content snapshot `cd5d66ba23caf3505aa364ee1ee8f083d51602ea`.
Pooled whole-command throughput increased 6.4993% (ratio 1.064993); the opposite-order
pair ratios were 1.059142 and 1.071235. Pooled child CPU per ID had ratio 1.004622.
The fixed screen rules passed, and all four outputs matched every byte of the
retained 84-file artifact and complete manifest. Original producers, verifiers
and duplicate cleanup all closed; independent saved-result review accepted the
comparison. Evidence remains under `native-owned-batch-screen-v1` in the external
`packing-document-shards-mainb448-20261010-v1` evidence root.

This measures the combined native API and RMCP bridge on one fixed shared-host
cohort, including command startup and publication. It does not establish isolated
native-call speedup, 500B-token throughput, GPU behavior or full RMCP qualification.
The new-version source artifact still requires an ordinary build/install, its
native extension controls and the exact locked RMCP integration gate before
adoption; the measured wheel overlays do not satisfy that delivery qualification.

## Experimental guarded match-state loop

The `0.14.0+rmcp.5` candidate replaces generic meta matching only for the existing
byte-exact guarded RMCP pattern. It shares an immutable forward lazy DFA and gives
each live iterator its own pooled cache guard. A single-pattern transition loop
updates the last greedy match offset without branching on each match state.
Public state APIs retain unknown-state resolution, dead/quit handling and the
one-byte-delayed end-of-input transition. Unicode tables, whitespace/contraction
restarts, independent allowed-special segment endings and alternative priority
remain unchanged. Other patterns still use the original fancy-regex path; BPE,
rank lookup, Python buffers and batching are unchanged.

This is an experimental native implementation. A segmentation component result
does not qualify complete token output, packing throughput or delivery. Native
API controls, exact full-cache parity, complete-command comparison against the
current pinned implementation and the final RMCP gate remain required.

## Indexed tier frames

The private `_TokenTierCodec` uses an immutable caller-supplied frequent-token
order and emits independent indexed blocks. `encode_frame` concatenates each
block's encoded bytes and sparse bit positions, with a separate little-endian
(cumulative tokens, payload end, block end) table. It releases the GIL over
immutable input bytes and returns owned byte strings. `decode_range` reads the
requested token range from one indexed block. The RMCP caller bounds a frame to
64 blocks and owns document accounting, physical shards and publication.

Native controls compare every original17-bit ID, independently constructed bit
codes and positions, partial blocks, invalid inputs, immutable ownership and
concurrent codec use. The corresponding real-corpus RMCP comparison measured
1.375901x whole-command throughput with1.29% additional CPU and byte-exact
logical output. This measures the combined native/caller format path; it is not
an isolated native speedup or a500B-token run. Final dependency-pinned RMCP
qualification remains separate.


## Bounded tier range batches (`0.14.0+rmcp.61.dev0`)

The private `_TokenTierCodec.decode_ranges` accepts ordered immutable block
bytes, sparse positions and token ranges. It appends the existing scalar decoder's
results into one owned buffer under one detached native call. It preserves
requested order and repeated ranges, and returns no partial result on failure.
Encoding, stored bytes, codebook and scalar decoding are unchanged. The caller
limits each batch to 64 block ranges and flushes before opening a new shard;
single-fragment reads continue through the scalar method.

Native controls passed 58 Rust and 411 Python cases. The paired RMCP caller
passed 46 tier/conditioning controls, including error precedence and the batch
bound. Twelve alternating comparisons of three real shuffled CPU updates
(3,066,853 input IDs per pass, eight passes per arm) measured 1.092573x CPU
microbatch construction throughput, bootstrap 95% interval 1.067117–1.129980.
Wall time candidate/baseline was 0.915181. Returned tensors, labels and document
metadata matched exactly. This includes CPU tensor allocation and filling,
not GPU execution or full training. It does not change the previously recorded
500B-token producer estimate. Final dependency-pinned RMCP qualification is
required before adoption.

An earlier unconditional batching screen regressed bulk reads beyond its fixed
limit and was rejected. The accepted caller only batches multiple fragments.
The unchanged scalar API remains available; no input-validation scans, hashes,
background tasks or persistent caches are added.

## Private model admission

The RMCP-only model helpers retain the existing ordered vocabulary, merge, byte-alphabet, and proof-quota rules while running their loops in the extension. Public encoding and generic callback behavior stay the same. `tests/test_rmcp_model.py` exercises rejection, callback ordering, quotas, and byte conversion.

## Consumed causal target bounds (`0.14.0+rmcp.123.targetprefixes1`)

The private `_encode_with_character_targets_prefixes` method consumes ordered
character target spans through the unchanged prefix encoder. It projects each
fresh Rust offset vector to its first and last overlapping token indices before
constructing Python results. Each result retains an independent mutable ID list;
only immutable Python integers are shared across common prefixes. Full offset
encoding and every public API remain unchanged. The consumer retains its original
ordered prefix-length and nonempty-target checks.

The complete native suites passed 70 release-mode Rust tests and 2,662 Python
tests against the normally installed wheel. New scalar-offset oracles exercise
Unicode, allowed-special policies, unsorted and repeated spans, size boundaries,
first-error order, concurrency and independent mutable lists. The Python suite
runs outside the source checkout, as installed-wheel tests require; the retained
first invocation's two nested imports instead selected the unbuilt checkout.

Combined with its RMCP caller, the fixed four-pair complete clean-token workload
used 6.73% less CPU and 4.48% less wall time at median paired ratios. All four
CPU and wall pairs improved, and all 184 output files and 180,957 ordered rows
matched exactly. Both native arms were freshly built with Rust 1.90.0 and the
same release flags. This shared-host comparison includes the caller and durable
publication; it does not establish isolated native, storage or training speed.
The excluded warmups were substantially slower. Original inputs and adverse
evidence remain; all ten generated output trees were removed after parity.
The RMCP lock update and complete repository gate remain required before adoption.
