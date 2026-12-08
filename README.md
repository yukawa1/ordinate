# Ordinate

Open-source scientific graphing and data analysis for macOS and Linux, in the spirit of OriginPro.
Native Qt desktop app. Not affiliated with OriginLab Corporation.

![A graph with error bars on a time axis](docs/graph.png)

## Install

### Ready-made packages

If there is a release yet, its packages are on the [Releases page](https://github.com/yukawa1/ordinate/releases).

- **macOS**: open the `.dmg` and drag Ordinate to Applications. The app is not notarized: if macOS refuses to open it the first time, go to System Settings > Privacy & Security and choose Open Anyway.
- **Ubuntu and Debian** (Ubuntu 22.04 or Debian 12 and newer on x86_64; Ubuntu 24.04 or Debian 13 on arm64): download the `.deb`, then `sudo apt install ./ordinate_*.deb`. To remove it: `sudo apt remove ordinate`.
- **Other Linux** (Ubuntu 22.04 or newer on x86_64, 24.04 on arm64, or similar): unpack the `.tar.gz` and run `ordinate/install.sh`.

### From source (Linux and macOS)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first, then:

    git clone https://github.com/yukawa1/ordinate.git
    cd ordinate
    ./install.sh

On a minimal Linux you may also need `sudo apt install libxcb-cursor0 libegl1`.

![The New graph window](docs/new-graph.png)

## What works (0.2)

- **Workbooks**: sheets, X/Y/Z/error column roles, long names and units, live column formulas (`col(A)*2 + sin(col(B))`), copy/paste with Excel
- **Import** CSV, text and Excel, or drag a file in. **Export** PDF, SVG, PNG, TIFF, CSV
- **Graphs**: line, scatter, error bars, step, area, column, histogram, box, violin, contour, heatmap, bubble, polar, 3D scatter, line and surface, double Y, inset layers, axis breaks, reference lines
- **Error bars** in X and Y, also asymmetric. **Dates and times** as a real time axis. Number formats, ticks and a second scale by formula
- **Grouped statistics graphs**: boxes, violins, means and data points by group, with significance marks
- **Panels**: several plots stacked, side by side or in a grid; combine existing graphs onto one page; shared axes
- **Worksheet tools**: find and replace, filter rows, transpose, stack columns, merge sheets, drag columns onto a graph
- **Edit on the page**: drag the legend, titles, text and layers anywhere; text, arrows, lines, rectangles and ellipses; double-click to edit, right-click for options
- **Curve fitting**: 17 functions, multi-peak fits, your own function, bounds, fixed parameters, weights, 95 % bands, residuals, robust fits that resist outliers
- **Global fits** of several data sets with shared parameters; **compare functions** by AICc, BIC and F tests
- **Peak Analyzer**: baseline, peak finding (also hidden peaks), and fitting or integrating, edited with the mouse
- **Crash recovery**: unsaved work is backed up every 30 seconds
- **Analysis**: smoothing, filters, derivative, integral, interpolation, FFT, baseline, peak finding, normalization
- **Statistics**: descriptive, t-tests, ANOVA with Tukey, Mann-Whitney, Kruskal-Wallis, correlation, normality
- **New graph** window: pictures of every type, those that suit your data first
- **Modern interface**: one window at a time, side by side or floating; light and dark themes, command search (Ctrl/Cmd+K), click a curve to style it
- **Measure on the graph**: drag a region to integrate, fit, find peaks or get statistics; read off points; mask outliers
- **Live results**: fits, analysis and measurements update when the data changes; change their parameters later
- **Batch processing**: repeat the analysis of one file on many, with one table of results
- **Templates**: save and reuse the look of a graph, journal and presentation sizes
- **Undo** for everything, Python console and scripts, `.ordx` project files (a zip of JSON and NumPy arrays)

## Not yet

Origin `.opj`/`.opju` files, FITS and HDF5 import.

## Run from source

Needs [uv](https://docs.astral.sh/uv/).

    uv run ordinate
    uv run pytest

## Build

    packaging/build-macos.sh

    docker build --platform linux/amd64 -t ordinate-build -f packaging/Dockerfile .
    mkdir -p out && docker run --rm --platform linux/amd64 -v "$PWD/out:/out" ordinate-build

For arm64 use `linux/arm64` and `--build-arg BASE=ubuntu:24.04`.

## Layout

- `src/ordinate/core`: data model, fitting, analysis, drawing. No GUI code; usable as a library.
- `src/ordinate/ui`: the Qt application.

## License

MIT. The packaged apps also contain Qt for Python (LGPL v3) and other open-source libraries under their own licenses; the list is in `THIRD-PARTY-LICENSES.txt` in each package and under Help > Licenses.
See [CONTRIBUTING.md](CONTRIBUTING.md) to help.
