# Project website

Static academic project page and experiment explorer for the CS449 phase-adaptive MPPI
project. It is plain HTML, CSS and JavaScript with no build framework. Everything it
shows is read from the archives under `data/`; nothing is simulated, trained or queried.

```
website/
  index.html              project page
  explorer/index.html     experiment explorer
  site.config.json        links, presentation video, hero and demonstration cases
  assets/css, assets/js   styles and scripts (site.js, explorer.js, common.js)
  assets/figures/         static figures (architecture.svg, variations, phases, height map)
scripts/website/
  build_site.py           builds website/_site from website/ and data/
  make_figures.py         regenerates the PNG figures in assets/figures/
```

## Run locally

```
python scripts/website/build_site.py --serve
```

Then open http://127.0.0.1:8000. Only `numpy` is needed. The build writes to
`website/_site/` (ignored by git) and never modifies `data/`. Opening `index.html`
straight from disk does not work, because the pages load JSON with `fetch`.

## What the build produces

- `data/results.json`: every number on the project page, recomputed from the saved
  ledgers (success counts, medians, paired McNemar tests, breakdowns). The page has no
  hand-typed result numbers; change the archives and rebuild instead.
- `data/catalog.json`: one entry per experiment group and case, with every method's run,
  its provenance (archive, reset hashes, trajectory hash, planner settings) and the paths
  of its trace and video.
- `data/traces/...json`: browser copies of the saved `.npz` traces (actions, end-effector,
  gripper, bowl and plate states, live FSM phases, selector decisions and Gemini scores).
- `media/...`: copies of the archived per-case videos (and the video named in `site.config.json`, if any).

Groups: the 108-scene 5–10 cm benchmark, the 45-scene 15–20 cm benchmark, the 45 hard
5–10 cm ablation scenes, the sampling-budget study and the nominal demonstrations. The
mapping from archive folders to groups and method names is `GROUPS` in `build_site.py`.

## Updating content

- **Report, code or data links**: edit `links` in `site.config.json`. A `null` link is
  not shown at all.
- **Video section**: hidden while `presentation.src` is `null`. To add a video, put the
  file in `docs/presentation/media/`, set `presentation.src` (and optionally
  `presentation.captions`) to `media/presentation/<file name>`, and set `links.video` to
  `"#video"`. The build copies only the files named there.
- **Hero and demonstration videos**: edit `hero` and `demos` in `site.config.json`. Each
  entry names a group, a case stem and the methods to show; the build fails if a case or
  method does not exist, so a typo cannot produce a broken video.
- **New experiment results**: add the archive folder to `GROUPS` in `build_site.py` and
  rebuild. Videos are picked up from the archive's `videos/` folders automatically.
- **Figures**: `python scripts/website/make_figures.py` regenerates `variations.png`,
  `heightmap.png` and `phases.png`. It needs Pillow, `ffmpeg` on the PATH and the local
  `data/nominal` scene files (Git LFS). The architecture diagram is hand-written SVG.

## Deploying with GitHub Pages

A Pages site is public even if the repository is private, and Pages on a private
repository requires a GitHub plan that supports it. Pages must be enabled once by a
repository admin: *Settings → Pages → Build and deployment → Source: GitHub Actions*.

The **Project website** workflow (`.github/workflows/pages.yml`) deploys automatically
whenever a push to `main` (including a merged pull request) changes `website/`,
`scripts/website/`, `data/evaluation/`, `data/nominal/`, `docs/presentation/media/` or the
workflow itself. Anything merged into `main` there goes live within a few minutes, so
review website changes in the pull request before merging.

It can also be run by hand from the Actions tab: with `deploy` unchecked it only builds
and uploads the site as an artifact for review; with `deploy` checked it publishes it.

All paths in the site are relative, so it works under a repository subpath such as
`https://<owner>.github.io/<repository>/`. The built site is about 75 MB: 33 MB of
archived case videos and 40 MB of trace JSON.

## Native MuJoCo replay (optional, local only)

The static site plays archived videos or draws the recorded states; it does not run
MuJoCo. To regenerate a video from a saved trajectory, run
`scripts/render_benchmark_videos.py` locally (in the WSL environment used for the
benchmarks). It resets the case, applies the saved actions and checks every state
against the trace before writing frames. There is deliberately no web endpoint for
running simulations.
