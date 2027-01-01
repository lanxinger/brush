use std::{path::PathBuf, sync::Arc};

use brush_async::Actor;
use burn::tensor::TensorData;
use rand::{SeedableRng, seq::SliceRandom};
use tokio::sync::{Mutex, mpsc};

use crate::{
    config::LoadDatasetConfig,
    scene::{Scene, SceneBatch, view_to_packed_data},
};

const PREFETCH_BATCHES: usize = 4;

/// Shared cache of GPU-ready scene batches. Each slot holds at most one
/// batch; once the running total passes `budget_bytes`, new batches bypass
/// the cache and just get re-decoded + re-packed on every visit.
///
/// Caching the packed batch (instead of the decoded `DynamicImage`) skips
/// the per-hit decode → premultiply → repack work. Cached buffers are put
/// behind a refcount first (see `share_packed`), so a hit doesn't copy the
/// pixels either: it hands out a view of the same allocation.
struct BatchCache {
    slots: Vec<Option<Arc<SceneBatch>>>,
    used_bytes: u64,
    budget_bytes: u64,
}

impl BatchCache {
    fn new(n_views: usize, budget_bytes: u64) -> Self {
        Self {
            slots: vec![None; n_views],
            used_bytes: 0,
            budget_bytes,
        }
    }

    fn get(&self, index: usize) -> Option<Arc<SceneBatch>> {
        self.slots[index].clone()
    }

    /// Whether `insert` would take this batch: nothing cached for the view
    /// yet, and it still fits the budget. Checked before caching so the
    /// packed bytes only get shared when they're actually going to be kept.
    ///
    /// Tracks exact bytes: rounding to whole MB let sub-MB images slip in
    /// for free and bypass the budget entirely.
    fn admits(&self, index: usize, batch: &SceneBatch) -> bool {
        self.slots[index].is_none() && self.used_bytes + batch.packed_bytes() < self.budget_bytes
    }

    fn insert(&mut self, index: usize, batch: Arc<SceneBatch>) {
        if !self.admits(index, &batch) {
            return;
        }
        self.used_bytes += batch.packed_bytes();
        self.slots[index] = Some(batch);
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SceneLoaderError {
    #[error("Scene loader failed to load {path}: {source}")]
    Image {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    #[error("Need at least one view in dataset")]
    EmptyScene,
    #[error("Scene loader channel closed unexpectedly")]
    Closed,
}

/// Every producer derives the same permutation for a given (seed, epoch).
/// Each takes its own positions in that order, even when it skips epochs.
struct ViewOrder {
    seed: u64,
    epoch: Option<usize>,
    order: Vec<usize>,
}

impl ViewOrder {
    fn new(n_views: usize, seed: u64) -> Self {
        Self {
            seed,
            epoch: None,
            order: (0..n_views).collect(),
        }
    }

    fn view_at(&mut self, n: usize) -> usize {
        let (epoch, pos) = (n / self.order.len(), n % self.order.len());
        if self.epoch != Some(epoch) {
            let mut rng = rand::rngs::StdRng::seed_from_u64(self.seed.wrapping_add(epoch as u64));
            // Start from the identity so the result is independent of the previous epoch.
            for (i, view) in self.order.iter_mut().enumerate() {
                *view = i;
            }
            self.order.shuffle(&mut rng);
            self.epoch = Some(epoch);
        }
        self.order[pos]
    }
}

pub struct SceneLoader {
    receivers: Vec<mpsc::Receiver<Result<SceneBatch, SceneLoaderError>>>,
    next: usize,
    // Owns the loader actor threads. Dropping cancels them; their
    // senders then drop, the channel closes, and `next_batch` returns.
    _actors: Vec<Actor>,
}

impl SceneLoader {
    pub fn new(scene: &Scene, seed: u64, config: &LoadDatasetConfig) -> Self {
        if scene.views.is_empty() {
            return Self {
                receivers: vec![],
                next: 0,
                _actors: vec![],
            };
        }

        // Use up to one actor thread per producer so synchronous image decode
        // can actually run in parallel. When fewer CPU threads are available,
        // multiple async producers share each actor and still overlap I/O.
        let available_parallelism =
            std::thread::available_parallelism().map_or(1, |parallelism| parallelism.get());
        let n_actors = loader_actor_count(available_parallelism, cfg!(target_family = "wasm"));

        let views = scene.views.clone();
        let cache = Arc::new(Mutex::new(BatchCache::new(
            views.len(),
            config.max_scene_batch_cache_size,
        )));
        let load_locks = Arc::new((0..views.len()).map(|_| Mutex::new(())).collect::<Vec<_>>());

        let actors: Vec<Actor> = (0..n_actors)
            .map(|i| Actor::new(&format!("dataloader-{i}")))
            .collect();
        let mut receivers = Vec::with_capacity(PREFETCH_BATCHES);
        for producer_idx in 0..PREFETCH_BATCHES {
            let views = views.clone();
            let cache = cache.clone();
            let load_locks = load_locks.clone();
            // Each producer reserves its only slot before decoding. Reading
            // these slots in turn preserves the shuffle across cache hits
            // and slow decodes while bounding queued + in-flight batches.
            let (tx, rx) = mpsc::channel(1);
            receivers.push(rx);
            actors[producer_idx % n_actors]
                .run(move || run_loader(views, cache, load_locks, tx, seed, producer_idx))
                .detach();
        }

        Self {
            receivers,
            next: 0,
            _actors: actors,
        }
    }

    pub async fn next_batch(&mut self) -> Result<SceneBatch, SceneLoaderError> {
        let Some(rx) = self.receivers.get_mut(self.next) else {
            return Err(SceneLoaderError::EmptyScene);
        };
        let batch = rx.recv().await.ok_or(SceneLoaderError::Closed)?;
        self.next = (self.next + 1) % self.receivers.len();
        batch
    }
}

fn loader_actor_count(available_parallelism: usize, is_wasm: bool) -> usize {
    if is_wasm {
        1
    } else {
        available_parallelism.clamp(1, PREFETCH_BATCHES)
    }
}

async fn run_loader(
    views: Arc<Vec<crate::scene::SceneView>>,
    cache: Arc<Mutex<BatchCache>>,
    load_locks: Arc<Vec<Mutex<()>>>,
    tx: mpsc::Sender<Result<SceneBatch, SceneLoaderError>>,
    seed: u64,
    mut position: usize,
) {
    let mut order = ViewOrder::new(views.len(), seed);
    loop {
        let Ok(permit) = tx.reserve().await else {
            break;
        };

        let index = order.view_at(position);
        position = position.wrapping_add(PREFETCH_BATCHES);
        let view = &views[index];

        let cached = cache.lock().await.get(index);

        let batch = if let Some(batch) = cached {
            // The cached buffer is refcounted, so this is a pointer bump
            // rather than a copy of the whole image.
            batch.as_ref().clone()
        } else {
            // Adjacent epochs may need the same uncached view. Serialize
            // only that view's miss and recheck the cache after waiting.
            let _load_guard = load_locks[index].lock().await;
            if let Some(batch) = cache.lock().await.get(index) {
                // This can become a hit while waiting for the per-view lock.
                // Cached TensorData owns shared bytes, so the clone is shallow.
                batch.as_ref().clone()
            } else {
                let raw = match view.image.load().await {
                    Ok(raw) => raw,
                    Err(source) => {
                        permit.send(Err(SceneLoaderError::Image {
                            path: view.image.path().to_owned(),
                            source,
                        }));
                        return;
                    }
                };
                let (img_packed, has_alpha) = view_to_packed_data(raw, view.image.alpha_mode());
                let mut batch = SceneBatch {
                    img_packed,
                    has_alpha,
                    alpha_mode: view.image.alpha_mode(),
                    camera: view.camera,
                    view_index: index,
                };

                let mut cache = cache.lock().await;
                if cache.admits(index, &batch) {
                    // Put the pixels behind a refcount before caching. This
                    // hand-off and every later hit then clone only the handle.
                    batch.img_packed = share_packed(batch.img_packed);
                    cache.insert(index, Arc::new(batch.clone()));
                }
                batch
            }
        };

        permit.send(Ok(batch));
        brush_async::yield_now().await;
    }
}

/// Move the packed pixels behind a refcount, so cloning the batch out of the
/// cache doesn't copy them. Uploading to the GPU is unaffected: that copies
/// into a staging buffer either way.
fn share_packed(data: TensorData) -> TensorData {
    let (bytes, shape, dtype) = data.into_parts();
    TensorData::from_bytes(bytes.into_shared(), shape, dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::wasm_bindgen_test;

    #[wasm_bindgen_test(unsupported = test)]
    fn tasks_share_one_epoch_order() {
        const VIEWS: usize = 7;
        // More tasks than views, so tasks skip epochs.
        const TASKS: usize = 11;
        let mut tasks: [_; TASKS] = std::array::from_fn(|_| ViewOrder::new(VIEWS, 42));
        let drawn: Vec<usize> = (0..VIEWS * 20)
            .map(|i| tasks[i % TASKS].view_at(i))
            .collect();
        for epoch in drawn.chunks(VIEWS) {
            let mut seen = epoch.to_vec();
            seen.sort_unstable();
            assert_eq!(seen, (0..VIEWS).collect::<Vec<_>>());
        }
        assert_ne!(drawn[..VIEWS], drawn[VIEWS..2 * VIEWS]);

        // Same seed, one task: identical order.
        let mut single = ViewOrder::new(VIEWS, 42);
        assert!(
            drawn
                .iter()
                .enumerate()
                .all(|(i, &view)| view == single.view_at(i))
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn loader_producers_are_bounded_by_prefetch_capacity() {
        assert_eq!(loader_actor_count(1, false), 1);
        assert_eq!(loader_actor_count(2, false), 2);
        assert_eq!(loader_actor_count(128, false), 4);
        assert_eq!(loader_actor_count(128, true), 1);

        assert!(
            loader_actor_count(128, false) <= PREFETCH_BATCHES,
            "loader actors exceeded prefetch capacity"
        );
    }

    #[cfg(not(target_family = "wasm"))]
    fn config() -> LoadDatasetConfig {
        use clap::Parser;
        #[derive(Parser)]
        struct TestCli {
            #[command(flatten)]
            dataset: LoadDatasetConfig,
        }
        TestCli::parse_from(["test"]).dataset
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn truncated_image_returns_decoder_error() {
        use crate::scene::{LoadImage, SceneView};
        use brush_render::camera::Camera;
        use brush_vfs::BrushVfs;
        use image::{Rgb, RgbImage};

        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("truncated.png");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(&path)
            .expect("save image");
        let mut bytes = std::fs::read(&path).expect("read image");
        let data_start = bytes.windows(4).position(|chunk| chunk == b"IDAT").unwrap() + 4;
        bytes.truncate(data_start);
        std::fs::write(&path, bytes).expect("truncate pixel data");
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        let image = LoadImage::new(vfs, "truncated.png".into(), None, 1920, None, false);
        assert_eq!(
            image.output_dimensions().await.expect("valid header"),
            (4, 2)
        );
        let scene = Scene::new(vec![SceneView {
            image,
            camera: Camera::default(),
        }]);
        let mut loader = SceneLoader::new(&scene, 0, &config());
        let result = loader.next_batch().await;
        assert!(
            matches!(result, Err(SceneLoaderError::Image { path, .. }) if path == std::path::Path::new("truncated.png"))
        );
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn empty_scene_and_closed_channel_return_errors() {
        let mut loader = SceneLoader::new(&Scene::new(vec![]), 0, &config());
        assert!(matches!(
            loader.next_batch().await,
            Err(SceneLoaderError::EmptyScene)
        ));

        let (tx, rx) = mpsc::channel(1);
        drop(tx);
        let mut loader = SceneLoader {
            receivers: vec![rx],
            next: 0,
            _actors: vec![],
        };
        assert!(matches!(
            loader.next_batch().await,
            Err(SceneLoaderError::Closed)
        ));
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn loader_delivers_batches_in_seeded_order() {
        use crate::scene::{LoadImage, SceneView};
        use brush_render::camera::Camera;
        use brush_vfs::BrushVfs;

        let dir = tempfile::tempdir().unwrap();
        image::RgbImage::new(4, 2)
            .save(dir.path().join("view.png"))
            .unwrap();
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.unwrap());
        let scene = Scene::new(vec![
            SceneView {
                image: LoadImage::new(vfs, "view.png".into(), None, 1920, None, false),
                camera: Camera::default(),
            };
            7
        ]);
        let mut loader = SceneLoader::new(&scene, u64::MAX, &config());
        let mut order = ViewOrder::new(scene.views.len(), u64::MAX);
        for i in 0..scene.views.len() * 4 {
            let batch = loader.next_batch().await.expect("batch");
            assert_eq!(batch.view_index, order.view_at(i));
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[tokio::test]
    async fn valid_image_batches_still_load_and_hit_the_cache() {
        use crate::scene::{LoadImage, SceneView};
        use brush_render::camera::Camera;
        use brush_vfs::BrushVfs;
        use image::{Rgb, RgbImage};

        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("image.png");
        RgbImage::from_pixel(4, 2, Rgb([10, 20, 30]))
            .save(&path)
            .expect("save image");
        let vfs = Arc::new(BrushVfs::from_path(dir.path()).await.expect("vfs"));
        let scene = Scene::new(vec![SceneView {
            image: LoadImage::new(vfs, "image.png".into(), None, 1920, None, false),
            camera: Camera::default(),
        }]);
        let mut loader = SceneLoader::new(&scene, 0, &config());
        let first = loader.next_batch().await.expect("first batch");
        // All producers serialize this view's first load and share its cache.
        // Removing the input makes subsequent decoding fail if the cache is lost.
        std::fs::remove_file(path).expect("remove cached input");
        for _ in 0..PREFETCH_BATCHES * 2 {
            let batch = loader.next_batch().await.expect("cached batch");
            assert_eq!(batch.view_index, 0);
            assert_eq!(batch.img_packed, first.img_packed);
        }
    }
}
