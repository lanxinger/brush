#![recursion_limit = "256"]
#![cfg(not(target_family = "wasm"))]

use brush_async::Actor;
use brush_process::DataSource;
use brush_process::RunningProcess;
use brush_process::config::TrainStreamConfig;
use brush_process::create_process;
use brush_process::message::ProcessMessage;
use brush_process::message::TrainMessage;

use clap::{
    CommandFactory, Error, FromArgMatches, Parser, builder::ArgPredicate, error::ErrorKind,
    parser::ValueSource,
};
use indicatif::{MultiProgress, ProgressBar, ProgressStyle};
use indicatif_log_bridge::LogWrapper;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tracing::trace_span;

#[derive(Parser)]
#[command(
    author,
    version = brush_process::VERSION,
    arg_required_else_help = false,
    about = "Brush - universal splats"
)]
pub struct Cli {
    /// Source to load from (path or URL).
    #[arg(value_name = "PATH_OR_URL")]
    pub source: Option<DataSource>,

    #[arg(
        long,
        default_value = "true",
        default_value_if("source", ArgPredicate::IsPresent, "false"),
        help = "Spawn a viewer to visualize the training"
    )]
    pub with_viewer: bool,

    #[clap(flatten)]
    pub train_stream: TrainStreamConfig,
}

/// Parsed CLI plus the training fields explicitly supplied by the user. This
/// keeps occurrence metadata without changing the public shape of [`Cli`].
pub struct ParsedCli {
    cli: Cli,
    explicit_train_fields: Vec<String>,
}

impl std::ops::Deref for ParsedCli {
    type Target = Cli;

    fn deref(&self) -> &Self::Target {
        &self.cli
    }
}

impl Cli {
    pub fn parse_with_explicit_fields() -> ParsedCli {
        Self::try_parse_from_with_explicit_fields(std::env::args_os())
            .unwrap_or_else(|error| error.exit())
    }

    pub fn try_parse_from_with_explicit_fields<I, T>(args: I) -> Result<ParsedCli, Error>
    where
        I: IntoIterator<Item = T>,
        T: Into<std::ffi::OsString> + Clone,
    {
        let command = Self::command();
        let train_fields: Vec<(String, String)> = command
            .get_arguments()
            .filter_map(|arg| {
                let id = arg.get_id().as_str();
                if matches!(id, "source" | "with_viewer") {
                    return None;
                }
                arg.get_long().map(|long| (id.to_owned(), long.to_owned()))
            })
            .collect();
        let mut matches = command.try_get_matches_from(args)?;
        let explicit_train_fields = train_fields
            .into_iter()
            .filter_map(|(id, long)| {
                (matches.value_source(&id) == Some(ValueSource::CommandLine)).then_some(long)
            })
            .collect();
        let cli = Self::from_arg_matches_mut(&mut matches)?;
        Ok(ParsedCli {
            cli,
            explicit_train_fields,
        })
    }

    pub fn validate(self) -> Result<Self, Error> {
        if !self.with_viewer && self.source.is_none() {
            return Err(Error::raw(
                ErrorKind::MissingRequiredArgument,
                "When --with-viewer is false, --source must be provided",
            ));
        }
        Ok(self)
    }
}

impl ParsedCli {
    pub fn validate(self) -> Result<Self, Error> {
        if !self.with_viewer && self.source.is_none() {
            return Err(Error::raw(
                ErrorKind::MissingRequiredArgument,
                "When --with-viewer is false, --source must be provided",
            ));
        }
        Ok(self)
    }
}

/// Build the training process described by `args`, or `None` if no source was
/// given. Shared by the standalone CLI binary and brush-app's headless path.
pub fn build_process(args: &Cli) -> Option<RunningProcess> {
    build_process_with_fields(args, &[])
}

/// Build a process from occurrence-aware parsed arguments.
pub fn build_parsed_process(args: &ParsedCli) -> Option<RunningProcess> {
    build_process_with_fields(&args.cli, &args.explicit_train_fields)
}

fn build_process_with_fields(
    args: &Cli,
    explicit_train_fields: &[String],
) -> Option<RunningProcess> {
    let source = args.source.clone()?;
    let cli_config = args.train_stream.clone();
    let explicit_train_fields = explicit_train_fields.to_vec();
    Some(create_process(source, async move |init| {
        Some(if explicit_train_fields.is_empty() {
            brush_process::args_file::merge_configs(&init, &cli_config)
        } else {
            brush_process::args_file::merge_explicit_cli_fields(
                &init,
                &cli_config,
                &explicit_train_fields,
            )
        })
    }))
}

/// Initialize the backend, then drive `process` to completion on the CLI UI.
pub async fn run_headless(
    process: RunningProcess,
    train_stream_config: TrainStreamConfig,
) -> Result<(), anyhow::Error> {
    let progress = init_cli_logging()?;
    // Open the device up front so it overlaps with mounting the dataset,
    // rather than on the first kernel.
    brush_process::burn_init_setup().await;
    run_cli_ui_with_progress(process, train_stream_config, progress).await
}

/// Ends the process with the outcome of a headless run, skipping the exit
/// handlers. The GPU device and its instance live in statics for the life of
/// the process, so the driver's exit handler would tear the driver down under
/// its own worker threads, which crashes some NVIDIA drivers.
#[cfg(not(target_family = "wasm"))]
pub fn exit_headless(result: Result<(), anyhow::Error>) -> ! {
    use std::io::Write;

    let code = match result {
        Ok(()) => 0,
        Err(error) => {
            let _ = writeln!(std::io::stderr(), "Error: {error:?}");
            1
        }
    };
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: `_exit` only ends the process.
    unsafe { libc::_exit(code) }
}

/// Install the CLI logger once, before GPU initialization, using `RUST_LOG`.
pub fn init_cli_logging() -> Result<MultiProgress, anyhow::Error> {
    static LOGGING: std::sync::OnceLock<Result<MultiProgress, String>> = std::sync::OnceLock::new();
    LOGGING
        .get_or_init(|| {
            let logger = env_logger::Builder::from_default_env()
                .target(env_logger::Target::Stdout)
                .build();
            let level = logger.filter();
            let multi = MultiProgress::new();
            LogWrapper::new(multi.clone(), logger)
                .try_init()
                .map_err(|error| format!("Failed to initialize CLI logger: {error}"))?;
            log::set_max_level(level);
            Ok(multi)
        })
        .as_ref()
        .cloned()
        .map_err(|error| anyhow::anyhow!("{error}"))
}

/// Run the CLI: pin the trainer stream to a dedicated [`Actor`] thread,
/// drive the indicatif UI on the main task.
pub async fn run_cli_ui(
    process: RunningProcess,
    train_stream_config: TrainStreamConfig,
) -> Result<(), anyhow::Error> {
    run_cli_ui_with_progress(process, train_stream_config, init_cli_logging()?).await
}

async fn run_cli_ui_with_progress(
    mut process: RunningProcess,
    mut train_stream_config: TrainStreamConfig,
    sp: MultiProgress,
) -> Result<(), anyhow::Error> {
    // Pump the trainer stream from a dedicated Actor thread; the
    // indicatif UI loop below consumes its output on the main task.
    let (tx, mut messages) = mpsc::unbounded_channel();
    let trainer = Actor::new("cli-trainer");
    let trainer_task = trainer.run(move || async move {
        while let Some(msg) = process.stream.next().await {
            let failed = msg.is_err();
            if tx.send(msg).is_err() || failed {
                break;
            }
        }
    });

    // Hold the actor for the lifetime of the UI loop; dropping it
    // would kill the pump.
    let _trainer = trainer;

    log::info!("Compute backend: {:?}", process.device);

    let main_spinner = ProgressBar::new_spinner().with_style(
        ProgressStyle::with_template("{spinner:.blue} {msg}")
            .expect("Invalid indacitif config")
            .tick_strings(&[
                "🖌️      ",
                "█🖌️     ",
                "▓█🖌️    ",
                "░▓█🖌️   ",
                "•░▓█🖌️  ",
                "·•░▓█🖌️ ",
                " ·•░▓🖌️ ",
                "  ·•░🖌️ ",
                "   ·•🖌️ ",
                "    ·🖌️ ",
                "     🖌️ ",
                "    🖌️ █",
                "   🖌️ █▓",
                "  🖌️ █▓░",
                " 🖌️ █▓░•",
                "🖌️ █▓░•·",
                "🖌️ ▓░•· ",
                "🖌️ ░•·  ",
                "🖌️ •·   ",
                "🖌️ ·    ",
                "🖌️      ",
            ]),
    );

    let stats_spinner = ProgressBar::new_spinner().with_style(
        ProgressStyle::with_template("{spinner:.blue} {msg}")
            .expect("Invalid indicatif config")
            .tick_strings(&["ℹ️", "ℹ️"]),
    );

    // Sized once the process emits its final config: the CLI args alone are
    // wrong when a dataset's args.txt is merged in.
    let train_progress = {
        let bar = ProgressBar::new(0)
        .with_style(
            ProgressStyle::with_template(
                "[{elapsed}] {bar:40.cyan/blue} {pos:>7}/{len:7} {msg} ({per_sec}, {eta} remaining)",
            )
            .expect("Invalid indicatif config").progress_chars("◍○○"),
        )
        .with_message("Steps");
        sp.add(bar)
    };

    let main_spinner = sp.add(main_spinner);
    main_spinner.enable_steady_tick(Duration::from_millis(120));

    let eval_spinner = sp.add(
        ProgressBar::new_spinner().with_style(
            ProgressStyle::with_template("{spinner:.blue} {msg}")
                .expect("Invalid indicatif config")
                .tick_strings(&["✅", "✅"]),
        ),
    );

    eval_spinner.set_message("waiting for dataset...");

    let stats_spinner = sp.add(stats_spinner);
    stats_spinner.set_message("Starting up");
    log::info!("Starting up");

    if cfg!(debug_assertions) {
        let _ =
            sp.println("ℹ️  running in debug mode, compile with --release for best performance");
    }

    #[allow(unused_mut)]
    let mut duration = Duration::from_secs(0);
    let mut done_training = false;
    let mut stream_error = None;

    while let Some(msg) = messages.recv().await {
        let _span = trace_span!("CLI UI").entered();

        let msg = match msg {
            Ok(msg) => msg,
            Err(error) => {
                // Don't print the error here. It'll bubble up and be printed as output.
                let _ = sp.println("❌ Encountered an error");
                stream_error = Some(error);
                break;
            }
        };

        match msg {
            ProcessMessage::NewProcess => {
                main_spinner.set_message("Starting process...");
            }
            ProcessMessage::StartLoading { name, training, .. } => {
                if !training {
                    // Display a big warning saying viewing splats from the CLI doesn't make sense.
                    let _ = sp.println("❌ Only training is supported in the CLI (try passing --with-viewer to view a splat)");
                    anyhow::bail!(
                        "Only training is supported in the CLI (use --with-viewer to view a splat)"
                    );
                }
                main_spinner.set_message(format!("Loading {name}..."));
            }
            ProcessMessage::SplatsUpdated { .. } => {}
            ProcessMessage::TrainMessage(train) => match train {
                TrainMessage::TrainConfig { config } => {
                    train_progress.set_length(config.train_config.total_iters() as u64);
                    train_stream_config = *config;
                }
                TrainMessage::Dataset { dataset } => {
                    let train_views = dataset.train.views.len();
                    let eval_views = dataset.eval.as_ref().map_or(0, |v| v.views.len());
                    log::info!(
                        "Loaded dataset with {train_views} training, {eval_views} eval views",
                    );
                    main_spinner.set_message(format!(
                        "Loading dataset with {train_views} training, {eval_views} eval views",
                    ));
                    if eval_views > 0 {
                        eval_spinner.set_message(format!(
                            "evaluating {} views every {} steps",
                            eval_views, train_stream_config.process_config.eval_every,
                        ));
                    } else {
                        eval_spinner.finish_and_clear();
                    }
                }
                TrainMessage::TrainStep {
                    iter,
                    total_elapsed,
                    lod_progress,
                    ..
                } => {
                    if let Some((lod, total_lods)) = lod_progress {
                        main_spinner.set_message(format!("LOD {lod}/{total_lods}"));
                    } else {
                        main_spinner.set_message("Training");
                    }
                    train_progress.set_position(iter as u64);
                    duration = total_elapsed;
                }
                TrainMessage::RefineStep {
                    cur_splat_count,
                    iter,
                    ..
                } => {
                    stats_spinner.set_message(format!("Current splat count {cur_splat_count}"));
                    log::info!("Refine iter {iter}, {cur_splat_count} splats.");
                }
                TrainMessage::EvalResult {
                    iter,
                    avg_psnr,
                    avg_ssim,
                    avg_masked_psnr,
                    avg_masked_ssim,
                    mean_mask_coverage,
                } => {
                    log::info!("Eval iter {iter}: PSNR {avg_psnr}, ssim {avg_ssim}");

                    let masked = avg_masked_psnr
                        .zip(avg_masked_ssim)
                        .zip(mean_mask_coverage)
                        .map_or_default(|((psnr, ssim), coverage)| {
                            format!(
                                ", masked PSNR {psnr:.2}, masked SSIM {ssim:.3} ({:.1}% coverage)",
                                coverage * 100.0
                            )
                        });
                    eval_spinner.set_message(format!(
                        "Eval iter {iter}: PSNR {avg_psnr:.2}, SSIM {avg_ssim:.3}{masked}"
                    ));
                }
                TrainMessage::DoneTraining => done_training = true,
            },
            ProcessMessage::DoneLoading => {
                log::info!("Completed loading.");
                main_spinner.set_message("Completed loading");
                stats_spinner.set_message("Completed loading");
            }
            ProcessMessage::Warning { error } => {
                // Alternate form prints the whole anyhow context chain.
                log::warn!("{error:#}");
                sp.println(format!("⚠️: {error:#}"))?;
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    // A closed channel can also mean the worker panicked. Drop the receiver
    // first so a still-running pump exits, then await the handle even after
    // DoneTraining so failures during shutdown cannot look like success.
    drop(messages);
    trainer_task.await;
    if let Some(error) = stream_error {
        return Err(error);
    }
    anyhow::ensure!(done_training, "Training stream closed before DoneTraining");

    let duration_secs = Duration::from_secs(duration.as_secs());
    let _ = sp.println(format!(
        "Training took {}",
        humantime::format_duration(duration_secs)
    ));

    log::info!(
        "Done training! Took {:?}.",
        humantime::format_duration(duration_secs)
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_test_stream(
        stream: impl brush_process::ProcessStream + 'static,
    ) -> Result<(), anyhow::Error> {
        let process = RunningProcess {
            stream: Box::pin(stream),
            splat_view: Default::default(),
            device: brush_process::default_device(),
        };
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(run_cli_ui_with_progress(
                process,
                TrainStreamConfig::default(),
                MultiProgress::with_draw_target(indicatif::ProgressDrawTarget::hidden()),
            ))
    }

    #[test]
    fn training_requires_completion_message() {
        let error = run_test_stream(tokio_stream::empty()).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Training stream closed before DoneTraining"
        );
        run_test_stream(tokio_stream::iter([Ok(ProcessMessage::TrainMessage(
            TrainMessage::DoneTraining,
        ))]))
        .unwrap();
    }

    #[test]
    fn training_preserves_stream_error_context_and_stops_polling() {
        let error = anyhow::anyhow!("original I/O failure").context("training stage");
        let stream = tokio_stream::iter([Err(error)]).chain(tokio_stream::iter([()]).map(|()| {
            panic!("must not poll a failed stream again");
        }));
        let error = run_test_stream(stream).unwrap_err();
        assert_eq!(format!("{error:#}"), "training stage: original I/O failure");
    }

    #[test]
    #[should_panic(expected = "original GPU worker failure")]
    fn training_propagates_worker_panic() {
        run_test_stream(tokio_stream::iter([()]).map(|()| {
            panic!("original GPU worker failure");
        }))
        .unwrap();
    }

    #[test]
    #[should_panic(expected = "GPU shutdown failure")]
    fn training_propagates_panic_after_completion() {
        let completed =
            tokio_stream::iter([Ok(ProcessMessage::TrainMessage(TrainMessage::DoneTraining))]);
        run_test_stream(completed.chain(tokio_stream::iter([()]).map(|()| {
            panic!("GPU shutdown failure");
        })))
        .unwrap();
    }

    #[test]
    fn training_propagates_error_after_completion() {
        let error = run_test_stream(tokio_stream::iter([
            Ok(ProcessMessage::TrainMessage(TrainMessage::DoneTraining)),
            Err(anyhow::anyhow!("shutdown failed")),
        ]))
        .unwrap_err();
        assert_eq!(error.to_string(), "shutdown failed");
    }

    #[test]
    fn tracks_explicit_default_valued_training_option() {
        let cli = Cli::try_parse_from_with_explicit_fields([
            "brush",
            "dataset",
            "--total-train-iters",
            "30000",
        ])
        .expect("CLI should parse");

        assert_eq!(
            cli.explicit_train_fields,
            vec!["total-train-iters".to_owned()]
        );
    }

    #[test]
    fn does_not_treat_top_level_options_as_training_overrides() {
        let cli = Cli::try_parse_from_with_explicit_fields(["brush", "dataset", "--with-viewer"])
            .expect("CLI should parse");

        assert!(cli.explicit_train_fields.is_empty());
    }

    #[test]
    fn parsed_explicit_default_overrides_saved_value_end_to_end() {
        let parsed = Cli::try_parse_from_with_explicit_fields([
            "brush",
            "dataset",
            "--total-train-iters",
            "30000",
        ])
        .expect("CLI should parse");
        let mut initial = TrainStreamConfig::default();
        initial.train_config.total_train_iters = 5000;

        let merged = brush_process::args_file::merge_explicit_cli_fields(
            &initial,
            &parsed.train_stream,
            &parsed.explicit_train_fields,
        );

        assert_eq!(merged.train_config.total_train_iters, 30_000);
    }

    #[test]
    fn parsed_explicit_false_disables_saved_boolean() {
        let parsed =
            Cli::try_parse_from_with_explicit_fields(["brush", "dataset", "--train-on-eval=false"])
                .expect("CLI should parse");
        let mut initial = TrainStreamConfig::default();
        initial.load_config.train_on_eval = true;

        let merged = brush_process::args_file::merge_explicit_cli_fields(
            &initial,
            &parsed.train_stream,
            &parsed.explicit_train_fields,
        );

        assert!(!merged.load_config.train_on_eval);
    }

    #[test]
    fn parsed_explicit_false_disables_saved_mask_inversion() {
        let parsed =
            Cli::try_parse_from_with_explicit_fields(["brush", "dataset", "--invert-masks=false"])
                .expect("CLI should parse an explicit false mask override");
        let mut initial = TrainStreamConfig::default();
        initial.load_config.invert_masks = true;

        let merged = brush_process::args_file::merge_explicit_cli_fields(
            &initial,
            &parsed.train_stream,
            &parsed.explicit_train_fields,
        );

        assert_eq!(parsed.explicit_train_fields, vec!["invert-masks"]);
        assert!(!merged.load_config.invert_masks);
    }

    #[test]
    fn optional_boolean_does_not_consume_following_source() {
        let bare = Cli::try_parse_from_with_explicit_fields([
            "brush",
            "--train-on-eval",
            "dataset",
            "--with-viewer",
        ])
        .expect("bare boolean must leave the positional source untouched");
        assert!(bare.train_stream.load_config.train_on_eval);
        assert!(bare.source.is_some());

        let explicit_false = Cli::try_parse_from_with_explicit_fields([
            "brush",
            "--train-on-eval=false",
            "dataset",
            "--with-viewer",
        ])
        .expect("equals-form boolean must leave the positional source untouched");
        assert!(!explicit_false.train_stream.load_config.train_on_eval);
        assert!(explicit_false.source.is_some());
    }

    #[test]
    fn parses_source_and_overrides() {
        let cli = Cli::try_parse_from([
            "brush-cli",
            "some/dataset/path",
            "--total-train-iters",
            "50",
            "--eval-split-every",
            "2",
            "--max-resolution",
            "512",
            "--sh-degree",
            "2",
            "--seed",
            "7",
        ])
        .unwrap();

        std::assert_matches!(
            &cli.source,
            Some(DataSource::Path(p)) if p == "some/dataset/path");
        // Passing a source flips the viewer default off.
        assert!(!cli.with_viewer);

        let ts = &cli.train_stream;
        assert_eq!(ts.train_config.total_train_iters, 50);
        assert_eq!(ts.train_config.total_iters(), 50); // No LOD levels by default.
        assert_eq!(ts.load_config.eval_split_every, Some(2));
        assert_eq!(ts.load_config.max_resolution, 512);
        assert_eq!(ts.model_config.sh_degree, 2);
        assert_eq!(ts.process_config.seed, 7);

        // A source without a viewer is a valid combination.
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn parses_url_source() {
        let cli = Cli::try_parse_from(["brush-cli", "https://example.com/data.zip"]).unwrap();
        std::assert_matches!(
            &cli.source,
            Some(DataSource::Url(u)) if u == "https://example.com/data.zip");
    }

    #[test]
    fn defaults_to_viewer_without_source() {
        let cli = Cli::try_parse_from(["brush-cli"]).unwrap();
        assert!(cli.source.is_none());
        assert!(cli.with_viewer);
        // Viewer without a source is valid (brush-app's default mode).
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn viewer_flag_with_source() {
        let cli = Cli::try_parse_from(["brush-cli", "some/path", "--with-viewer"]).unwrap();
        assert!(cli.with_viewer);
        assert!(cli.source.is_some());
        assert!(cli.validate().is_ok());
    }

    #[test]
    fn validate_rejects_headless_without_source() {
        let mut cli = Cli::try_parse_from(["brush-cli"]).unwrap();
        cli.with_viewer = false;
        let Err(err) = cli.validate() else {
            panic!("expected validation error")
        };
        assert_eq!(err.kind(), ErrorKind::MissingRequiredArgument);
    }

    #[test]
    fn rejects_unknown_flag() {
        assert!(Cli::try_parse_from(["brush-cli", "--not-a-real-flag"]).is_err());
    }

    #[test]
    fn version_includes_build_provenance() {
        let command = Cli::command();
        let version = command.get_version().expect("version is configured");

        assert!(version.contains(env!("CARGO_PKG_VERSION")));
        assert!(version.contains(brush_process::BUILD_ID));
    }
}
