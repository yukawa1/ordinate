# Linux build. Qt sets the minimum: Ubuntu 22.04 on x86_64, 24.04 on arm64 (--build-arg BASE=ubuntu:24.04).
ARG BASE=ubuntu:22.04
FROM ${BASE}
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl binutils xvfb xauth \
    libgl1 libegl1 libglib2.0-0 libfontconfig1 libdbus-1-3 libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 \
    libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-randr0 libxcb-xfixes0 libxcb-sync1
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/venv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE .python-version ./
COPY src src
COPY tests tests
COPY packaging packaging
RUN uv sync -q
CMD QT_QPA_PLATFORM=offscreen uv run pytest -q && packaging/build-linux.sh && xvfb-run -a dist/ordinate/ordinate --smoke-test && cp dist/*.tar.gz dist/*.deb /out/
