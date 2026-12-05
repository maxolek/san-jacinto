use std::{
    fs::{self, File},
    io::{self, BufReader, BufWriter, Seek, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use oorandom::Rand64;
use sfbinpack::{
    ChunkReader, CompressedTrainingDataEntryWriter, TrainingDataEntry,
    chess::{piecetype::PieceType, r#move::MoveType},
    read_chunk_into,
};

const DEFAULT_POSITIONS: usize = 10_000_000;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
const MAX_INITIAL_CAPACITY: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SampleMode {
    Reservoir(usize),
    Maximize,
}

struct Config {
    inputs: Vec<PathBuf>,
    output: PathBuf,
    mode: SampleMode,
    apply_filter: bool,
    threads: usize,
    seed: u128,
}

fn default_seed() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("System time before UNIX_EPOCH")
        .as_nanos()
}

fn default_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(4).max(1)
}

fn parse_usize_underscores(s: &str, flag: &str) -> Result<usize, String> {
    let cleaned: String = s.chars().filter(|&c| c != '_').collect();
    cleaned
        .parse::<usize>()
        .map_err(|e| format!("Invalid value '{s}' for {flag}: {e}"))
}

fn parse_u128_underscores(s: &str, flag: &str) -> Result<u128, String> {
    let cleaned: String = s.chars().filter(|&c| c != '_').collect();
    cleaned
        .parse::<u128>()
        .map_err(|e| format!("Invalid value '{s}' for {flag}: {e}"))
}

fn print_usage() {
    println!(
        "\
Usage: presample_val --input <PATH>... --output <PATH> [OPTIONS]

Uniformly reservoir-samples N positions across one or more Stockfish .binpack
files (Algorithm L) and writes a pre-sampled .binpack file for fast validation
loading.

Options:
  -i, --input <PATH>       Input .binpack file (repeatable)
  -o, --output <PATH>      Output .binpack file
  -n, --positions <N>      Number of positions to sample [default: {DEFAULT_POSITIONS}]
      --maximize           Stream every position passing the filter (no cap, constant memory)
      --filter             Apply nnue/v2+v3 quiet filter (ply>=16, !check, |score|<=10000, quiet normal move)
  -t, --threads <N>        Decoder worker threads [default: available CPU cores]
      --seed <N>           RNG seed (u128) [default: current timestamp]
  -f, --force              Overwrite output file if it already exists
  -h, --help               Show this help message"
    );
}

fn parse_args<I>(args: I) -> Result<Option<Config>, String>
where
    I: IntoIterator<Item = String>,
{
    let mut inputs = Vec::new();
    let mut output: Option<PathBuf> = None;
    let mut positions: Option<usize> = None;
    let mut maximize = false;
    let mut apply_filter = false;
    let mut threads = default_threads();
    let mut seed = default_seed();
    let mut force = false;

    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "-i" | "--input" => {
                let val = iter.next().ok_or_else(|| format!("Missing value for {arg}"))?;
                inputs.push(PathBuf::from(val));
            }
            "-o" | "--output" => {
                let val = iter.next().ok_or_else(|| format!("Missing value for {arg}"))?;
                output = Some(PathBuf::from(val));
            }
            "-n" | "--positions" => {
                let val = iter.next().ok_or_else(|| format!("Missing value for {arg}"))?;
                positions = Some(parse_usize_underscores(&val, &arg)?);
            }
            "--maximize" | "--all" => maximize = true,
            "--filter" => apply_filter = true,
            "-t" | "--threads" => {
                let val = iter.next().ok_or_else(|| format!("Missing value for {arg}"))?;
                threads = parse_usize_underscores(&val, &arg)?;
            }
            "--seed" => {
                let val = iter.next().ok_or_else(|| format!("Missing value for {arg}"))?;
                seed = parse_u128_underscores(&val, &arg)?;
            }
            "-f" | "--force" => force = true,
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if inputs.is_empty() {
        return Err("At least one --input path is required".to_string());
    }
    let output = output.ok_or_else(|| "--output path is required".to_string())?;
    let mode = match (maximize, positions) {
        (true, Some(_)) => {
            return Err("--maximize cannot be combined with --positions".to_string());
        }
        (true, None) => SampleMode::Maximize,
        (false, Some(n)) => {
            if n == 0 {
                return Err("--positions must be greater than 0".to_string());
            }
            SampleMode::Reservoir(n)
        }
        (false, None) => SampleMode::Reservoir(DEFAULT_POSITIONS),
    };
    if threads == 0 {
        return Err("--threads must be greater than 0".to_string());
    }

    for path in &inputs {
        if !path.is_file() {
            return Err(format!("Input file does not exist: {}", path.display()));
        }
    }
    if output.exists() && !force {
        return Err(format!(
            "Output file already exists (pass --force to overwrite): {}",
            output.display()
        ));
    }

    Ok(Some(Config { inputs, output, mode, apply_filter, threads, seed }))
}

fn passes_quiet_filter(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn next_unit_f64(rng: &mut Rand64) -> f64 {
    // Strictly inside (0.0, 1.0) so ln() and (-w).ln_1p() stay finite.
    ((rng.rand_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
}

fn next_w_factor(rng: &mut Rand64, target: usize) -> f64 {
    let factor = (next_unit_f64(rng).ln() / target as f64).exp();
    factor.min(f64::from_bits(1.0f64.to_bits() - 1))
}

fn draw_skip(rng: &mut Rand64, w: f64) -> u64 {
    if w <= 0.0 {
        return u64::MAX;
    }
    let denom = (-w).ln_1p();
    if denom >= 0.0 || !denom.is_finite() {
        return 0;
    }
    let skip = (next_unit_f64(rng).ln() / denom).floor();
    if !skip.is_finite() || skip >= u64::MAX as f64 {
        u64::MAX
    } else if skip <= 0.0 {
        0
    } else {
        skip as u64
    }
}

/// Kim-Hung Li's Algorithm L reservoir sampler over a stream of `T`.
struct ReservoirSampler<T> {
    sample: Vec<T>,
    target: usize,
    seen: usize,
    replaced: usize,
    rng: Rand64,
    w: f64,
    skip: u64,
    initialized_skip: bool,
}

impl<T: Copy> ReservoirSampler<T> {
    fn new(target: usize, seed: u128) -> Self {
        assert!(target > 0);
        Self {
            sample: Vec::with_capacity(target.min(MAX_INITIAL_CAPACITY)),
            target,
            seen: 0,
            replaced: 0,
            rng: Rand64::new(seed),
            w: 0.0,
            skip: 0,
            initialized_skip: false,
        }
    }

    fn push_slice(&mut self, items: &[T]) {
        let mut offset = 0;

        if self.sample.len() < self.target {
            let take = (self.target - self.sample.len()).min(items.len());
            self.sample.extend_from_slice(&items[..take]);
            offset += take;
            self.seen += take;

            if self.sample.len() == self.target && !self.initialized_skip {
                self.w = next_w_factor(&mut self.rng, self.target);
                self.skip = draw_skip(&mut self.rng, self.w);
                self.initialized_skip = true;
            }
        }

        while offset < items.len() {
            let remaining = (items.len() - offset) as u64;
            if self.skip >= remaining {
                self.skip -= remaining;
                self.seen += remaining as usize;
                break;
            }

            let step = self.skip as usize;
            offset += step;
            self.seen += step + 1;

            let idx = self.rng.rand_range(0..self.target as u64) as usize;
            self.sample[idx] = items[offset];
            offset += 1;
            self.replaced += 1;

            self.w *= next_w_factor(&mut self.rng, self.target);
            self.skip = draw_skip(&mut self.rng, self.w);
        }
    }

    fn finish_shuffled(mut self) -> (Vec<T>, usize, usize) {
        for i in (1..self.sample.len()).rev() {
            let idx = self.rng.rand_range(0..i as u64 + 1) as usize;
            self.sample.swap(idx, i);
        }
        (self.sample, self.seen, self.replaced)
    }
}

type DecodePipeline = (
    u64,                                        // total_bytes
    Arc<AtomicU64>,                             // loaded_bytes
    Arc<AtomicU64>,                             // total_decoded (positions decoded before filter)
    mpsc::Receiver<Vec<TrainingDataEntry>>,      // decoded batches (post-filter)
    thread::JoinHandle<io::Result<()>>,         // reader handle
    Vec<thread::JoinHandle<()>>,                // worker handles
);

/// Spawns the multi-threaded decode pipeline shared by both reservoir and maximize modes.
///
/// A single reader thread reads raw chunks from all input files and distributes them to
/// `config.threads` worker threads. Each worker decodes the chunk, optionally applies the
/// quiet filter, and sends a Vec of kept entries to the returned receiver.
fn spawn_decode_pipeline(config: &Config) -> io::Result<DecodePipeline> {
    // Sum total input bytes for progress reporting.
    let mut total_bytes: u64 = 0;
    for path in &config.inputs {
        total_bytes += fs::metadata(path)
            .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?
            .len();
    }

    let loaded_bytes = Arc::new(AtomicU64::new(0));
    let total_decoded = Arc::new(AtomicU64::new(0));

    // Reader → workers channel: raw chunk bytes.
    let (chunk_tx, chunk_rx) = mpsc::sync_channel::<Vec<u8>>(config.threads * 2);
    let chunk_rx = Arc::new(Mutex::new(chunk_rx));

    // Workers → consumer channel: decoded (and possibly filtered) entry batches.
    let (entry_tx, entry_rx) = mpsc::sync_channel::<Vec<TrainingDataEntry>>(config.threads * 2);

    // Reader thread: reads raw chunks from every input file.
    let inputs = config.inputs.clone();
    let loaded_bytes_reader = Arc::clone(&loaded_bytes);
    let reader_handle = thread::Builder::new()
        .name("reader".into())
        .spawn(move || -> io::Result<()> {
            for path in &inputs {
                let mut file = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
                loop {
                    let mut chunk = Vec::new();
                    let has_more = read_chunk_into(&mut file, &mut chunk)
                        .map_err(|e| io::Error::other(format!("{}: {e:?}", path.display())))?;
                    let pos = file.stream_position().unwrap_or(0);
                    loaded_bytes_reader.store(pos, Ordering::Relaxed);
                    if chunk.is_empty() {
                        break;
                    }
                    if chunk_tx.send(chunk).is_err() {
                        return Ok(()); // consumer dropped
                    }
                    if !has_more {
                        break;
                    }
                }
            }
            Ok(())
        })
        .map_err(|e| io::Error::other(format!("Failed to spawn reader thread: {e}")))?;

    // Worker threads: decode chunks and optionally filter.
    let apply_filter = config.apply_filter;
    let total_decoded_workers = Arc::clone(&total_decoded);
    let mut worker_handles = Vec::with_capacity(config.threads);
    for i in 0..config.threads {
        let chunk_rx = Arc::clone(&chunk_rx);
        let entry_tx = entry_tx.clone();
        let total_decoded_w = Arc::clone(&total_decoded_workers);
        let handle = thread::Builder::new()
            .name(format!("worker-{i}"))
            .spawn(move || {
                loop {
                    let chunk = {
                        let rx = chunk_rx.lock().unwrap();
                        match rx.recv() {
                            Ok(c) => c,
                            Err(_) => break,
                        }
                    };
                    let mut reader = ChunkReader::default();
                    let mut batch = Vec::new();
                    let mut decoded_local = 0u64;
                    while reader.has_next(&chunk) {
                        let entry = reader.next(&chunk);
                        decoded_local += 1;
                        if !apply_filter || passes_quiet_filter(&entry) {
                            batch.push(entry);
                        }
                    }
                    total_decoded_w.fetch_add(decoded_local, Ordering::Relaxed);
                    if !batch.is_empty() && entry_tx.send(batch).is_err() {
                        break;
                    }
                }
            })
            .unwrap();
        worker_handles.push(handle);
    }
    drop(entry_tx); // drop the original sender so the receiver sees EOF when all workers finish

    Ok((total_bytes, loaded_bytes, total_decoded, entry_rx, reader_handle, worker_handles))
}

fn sample_binpacks(config: &Config, target: usize) -> io::Result<(Vec<TrainingDataEntry>, usize, usize, usize, u64)> {
    let (total_bytes, loaded_bytes, total_decoded, decoded_receiver, reader_handle, worker_handles) =
        spawn_decode_pipeline(config)?;

    let mut sampler = ReservoirSampler::new(target, config.seed);
    let started = Instant::now();
    let mut last_report = started;

    while let Ok(batch) = decoded_receiver.recv() {
        sampler.push_slice(&batch);

        if last_report.elapsed() >= PROGRESS_INTERVAL {
            let elapsed = started.elapsed().as_secs_f64();
            let bytes = loaded_bytes.load(Ordering::Relaxed);
            let decoded = total_decoded.load(Ordering::Relaxed) as usize;
            let decoded_display = decoded.max(sampler.seen);
            let pct = if total_bytes == 0 {
                100.0
            } else {
                bytes as f64 / total_bytes as f64 * 100.0
            };
            let loaded_mib = bytes as f64 / (1024.0 * 1024.0);
            let total_mib = total_bytes as f64 / (1024.0 * 1024.0);
            let rate = decoded_display as f64 / elapsed;
            let keep_pct = if decoded_display == 0 {
                0.0
            } else {
                sampler.seen as f64 / decoded_display as f64 * 100.0
            };

            if sampler.sample.len() < target {
                println!(
                    "[presample] input {pct:.1}% ({loaded_mib:.0}/{total_mib:.0} MiB); decoded {decoded_display} ({} kept, {keep_pct:.1}%); filling sample {}/{} ({:.1}%); {rate:.0} pos/s, {elapsed:.0}s",
                    sampler.seen,
                    sampler.sample.len(),
                    target,
                    sampler.sample.len() as f64 / target as f64 * 100.0,
                );
            } else {
                println!(
                    "[presample] input {pct:.1}% ({loaded_mib:.0}/{total_mib:.0} MiB); decoded {decoded_display} ({} kept, {keep_pct:.1}%); reservoir {}/{} ({} replacements); {rate:.0} pos/s, {elapsed:.0}s",
                    sampler.seen,
                    sampler.sample.len(),
                    target,
                    sampler.replaced,
                );
            }
            io::stdout().flush()?;
            last_report = Instant::now();
        }
    }

    reader_handle.join().expect("Reader thread panicked")?;
    for handle in worker_handles {
        handle.join().expect("Worker thread panicked");
    }

    let decoded = (total_decoded.load(Ordering::Relaxed) as usize).max(sampler.seen);
    let (sample, kept, replaced) = sampler.finish_shuffled();
    Ok((sample, decoded, kept, replaced, total_bytes))
}

/// Streaming mode: writes every kept position directly to the output binpack,
/// using constant memory regardless of input size.
fn maximize_binpacks(config: &Config) -> Result<(usize, usize, u64), String> {
    let (total_bytes, loaded_bytes, total_decoded, decoded_receiver, reader_handle, worker_handles) =
        spawn_decode_pipeline(config)
            .map_err(|e| format!("Failed setting up decode pipeline: {e}"))?;

    let tmp_path = config.output.with_extension("binpack.tmp");
    if let Some(parent) = config.output.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create output directory {}: {e}", parent.display()))?;
    }

    let file = File::create(&tmp_path)
        .map_err(|e| format!("Failed to create {}: {e}", tmp_path.display()))?;
    let mut writer = CompressedTrainingDataEntryWriter::new(BufWriter::with_capacity(4 * 1024 * 1024, file))
        .map_err(|e| format!("Failed to initialize binpack writer: {e:?}"))?;

    let started = Instant::now();
    let mut last_report = started;
    let mut written = 0usize;

    let result = (|| -> Result<(), String> {
        while let Ok(batch) = decoded_receiver.recv() {
            for entry in &batch {
                writer
                    .write_entry(entry)
                    .map_err(|e| format!("Failed to write binpack entry: {e:?}"))?;
                written += 1;
            }

            if last_report.elapsed() >= PROGRESS_INTERVAL {
                let elapsed = started.elapsed().as_secs_f64();
                let bytes = loaded_bytes.load(Ordering::Relaxed);
                let decoded = (total_decoded.load(Ordering::Relaxed) as usize).max(written);
                let pct = if total_bytes == 0 {
                    100.0
                } else {
                    bytes as f64 / total_bytes as f64 * 100.0
                };
                let loaded_mib = bytes as f64 / (1024.0 * 1024.0);
                let total_mib = total_bytes as f64 / (1024.0 * 1024.0);
                let rate = decoded as f64 / elapsed;
                let keep_pct = if decoded == 0 {
                    0.0
                } else {
                    written as f64 / decoded as f64 * 100.0
                };
                println!(
                    "[presample] input {pct:.1}% ({loaded_mib:.0}/{total_mib:.0} MiB); decoded {decoded} ({written} kept, {keep_pct:.1}%); streaming to output; {rate:.0} pos/s, {elapsed:.0}s",
                );
                io::stdout().flush().map_err(|e| format!("flush: {e}"))?;
                last_report = Instant::now();
            }
        }
        Ok(())
    })();

    reader_handle.join().expect("Reader thread panicked")
        .map_err(|e| format!("Reader thread error: {e}"))?;
    for handle in worker_handles {
        handle.join().expect("Worker thread panicked");
    }

    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return result.map(|_| unreachable!());
    }

    writer.flush_and_end();
    drop(writer);
    fs::rename(&tmp_path, &config.output)
        .map_err(|e| format!("Failed to rename {} to {}: {e}", tmp_path.display(), config.output.display()))?;

    let decoded = (total_decoded.load(Ordering::Relaxed) as usize).max(written);
    Ok((decoded, written, total_bytes))
}

fn write_binpack(path: &Path, entries: &[TrainingDataEntry]) -> Result<u64, String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create output directory {}: {e}", parent.display()))?;
    }

    let tmp_path = path.with_extension("binpack.tmp");
    let result = (|| -> Result<u64, String> {
        let file = File::create(&tmp_path)
            .map_err(|e| format!("Failed to create {}: {e}", tmp_path.display()))?;
        let mut writer = CompressedTrainingDataEntryWriter::new(BufWriter::with_capacity(4 * 1024 * 1024, file))
            .map_err(|e| format!("Failed to initialize binpack writer: {e:?}"))?;

        for entry in entries {
            writer
                .write_entry(entry)
                .map_err(|e| format!("Failed to write binpack entry: {e:?}"))?;
        }
        writer.flush_and_end();
        let bytes = writer.written_bytes();
        drop(writer);
        fs::rename(&tmp_path, path)
            .map_err(|e| format!("Failed to rename {} to {}: {e}", tmp_path.display(), path.display()))?;
        Ok(bytes)
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    result
}

fn run() -> Result<(), String> {
    let Some(config) = parse_args(std::env::args().skip(1))? else {
        return Ok(());
    };

    let mode_str = match config.mode {
        SampleMode::Reservoir(n) => format!("reservoir({n})"),
        SampleMode::Maximize => "maximize (keep all passing positions)".to_string(),
    };
    println!("Presampling validation binpack");
    println!("  Inputs    : {}", config.inputs.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "));
    println!("  Output    : {}", config.output.display());
    println!("  Mode      : {mode_str}");
    println!("  Filter    : {}", if config.apply_filter { "quiet (v2/v3 train_filter)" } else { "none (all positions)" });
    println!("  Threads   : {}", config.threads);
    if let SampleMode::Reservoir(_) = config.mode {
        println!("  Seed      : {}", config.seed);
    }

    let timer = Instant::now();

    match config.mode {
        SampleMode::Reservoir(target) => {
            let (sample, decoded, kept, replaced, total_bytes) = sample_binpacks(&config, target)
                .map_err(|e| format!("Failed while sampling input binpack(s): {e}"))?;

            if sample.is_empty() {
                return Err("No positions matched across the input binpack(s)".to_string());
            }

            let scan_secs = timer.elapsed().as_secs_f64();
            let keep_pct = if decoded == 0 { 0.0 } else { kept as f64 / decoded as f64 * 100.0 };
            println!(
                "[presample] scan complete: {:.1} MiB, {decoded} decoded ({kept} kept, {keep_pct:.1}%), {}/{target} sampled ({replaced} replacements) in {scan_secs:.1}s",
                total_bytes as f64 / (1024.0 * 1024.0),
                sample.len(),
            );

            let write_timer = Instant::now();
            let out_bytes = write_binpack(&config.output, &sample)?;
            println!(
                "[presample] wrote {} positions ({:.1} MiB) to {} in {:.1}s (total {:.1}s)",
                sample.len(),
                out_bytes as f64 / (1024.0 * 1024.0),
                config.output.display(),
                write_timer.elapsed().as_secs_f64(),
                timer.elapsed().as_secs_f64(),
            );
        }
        SampleMode::Maximize => {
            let (decoded, written, total_bytes) = maximize_binpacks(&config)?;

            if written == 0 {
                return Err("No positions matched across the input binpack(s)".to_string());
            }

            let elapsed = timer.elapsed().as_secs_f64();
            let keep_pct = if decoded == 0 { 0.0 } else { written as f64 / decoded as f64 * 100.0 };
            println!(
                "[presample] complete: {:.1} MiB input, {decoded} decoded, {written} kept ({keep_pct:.1}%), streamed to {} in {elapsed:.1}s",
                total_bytes as f64 / (1024.0 * 1024.0),
                config.output.display(),
            );
        }
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sfbinpack::chess::position::Position;
    use sfbinpack::chess::coords::Square;

    #[test]
    fn algorithm_l_samples_uniformly_across_stream() {
        let total = 20usize;
        let k = 5usize;
        let trials = 4000usize;
        let mut counts = vec![0usize; total];

        for trial in 0..trials {
            let mut sampler = ReservoirSampler::new(k, trial as u128 + 1);
            let stream: Vec<usize> = (0..total).collect();
            for chunk in stream.chunks(7) {
                sampler.push_slice(chunk);
            }
            let (sample, seen, _) = sampler.finish_shuffled();
            assert_eq!(seen, total);
            assert_eq!(sample.len(), k);
            for idx in sample {
                counts[idx] += 1;
            }
        }

        let expected = (trials * k) as f64 / total as f64;
        for (item, &count) in counts.iter().enumerate() {
            let rel_err = (count as f64 - expected).abs() / expected;
            assert!(
                rel_err < 0.15,
                "item {item} sampled {count} times vs expected {expected:.1} (rel_err={rel_err:.3})"
            );
        }
    }

    #[test]
    fn algorithm_l_keeps_all_when_stream_smaller_than_target() {
        let mut sampler = ReservoirSampler::new(100, 42);
        sampler.push_slice(&[10, 20, 30]);
        sampler.push_slice(&[40, 50]);
        let (mut sample, seen, replaced) = sampler.finish_shuffled();
        sample.sort_unstable();
        assert_eq!(seen, 5);
        assert_eq!(replaced, 0);
        assert_eq!(sample, vec![10, 20, 30, 40, 50]);
    }

    #[test]
    fn roundtrip_write_and_read_binpack() {
        let dir = std::env::temp_dir().join(format!("presample_val_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let out_path = dir.join("sample.binpack");

        let pos = Position::new();
        let entry = TrainingDataEntry {
            pos,
            mv: sfbinpack::chess::r#move::Move::normal(
                Square::from_string("e2").unwrap(),
                Square::from_string("e4").unwrap(),
            ),
            score: 25,
            ply: 16,
            result: 1,
        };
        let entries = vec![entry; 10];
        let written = write_binpack(&out_path, &entries).unwrap();
        assert!(written > 0);

        let mut file = File::open(&out_path).unwrap();
        let mut chunk = Vec::new();
        let mut read_count = 0usize;
        while read_chunk_into(&mut file, &mut chunk).unwrap() {
            let mut reader = ChunkReader::default();
            while reader.has_next(&chunk) {
                let got = reader.next(&chunk);
                assert_eq!(got.score, 25);
                assert_eq!(got.ply, 16);
                assert_eq!(got.result, 1);
                read_count += 1;
            }
        }
        assert_eq!(read_count, 10);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn quiet_filter_rejects_noisy_positions() {
        let quiet_pos = Position::new();
        let quiet_mv = sfbinpack::chess::r#move::Move::normal(
            Square::from_string("e2").unwrap(),
            Square::from_string("e4").unwrap(),
        );
        let base = TrainingDataEntry {
            pos: quiet_pos,
            mv: quiet_mv,
            score: 100,
            ply: 16,
            result: 0,
        };
        assert!(passes_quiet_filter(&base));

        let low_ply = TrainingDataEntry { ply: 15, ..base };
        assert!(!passes_quiet_filter(&low_ply));

        let high_score = TrainingDataEntry { score: 10001, ..base };
        assert!(!passes_quiet_filter(&high_score));

        let capture_pos = Position::from_fen("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2").unwrap();
        let capture = TrainingDataEntry {
            pos: capture_pos,
            mv: sfbinpack::chess::r#move::Move::normal(
                Square::from_string("e4").unwrap(),
                Square::from_string("d5").unwrap(),
            ),
            ..base
        };
        assert!(!passes_quiet_filter(&capture));

        let check_pos = Position::from_fen("rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2").unwrap();
        let in_check = TrainingDataEntry {
            pos: check_pos,
            mv: sfbinpack::chess::r#move::Move::normal(
                Square::from_string("g7").unwrap(),
                Square::from_string("g6").unwrap(),
            ),
            ..base
        };
        assert!(!passes_quiet_filter(&in_check));
    }
}
