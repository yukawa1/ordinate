# Contributing

Bug reports, feature requests and pull requests are welcome.

    uv run ordinate        # start the app
    QT_QPA_PLATFORM=offscreen uv run pytest

Please add a test with each change. A few rules the code relies on:

- `src/ordinate/core` has no GUI code.
- Column arrays, lists and dicts on model objects are replaced, never changed in place: undo snapshots share them.
- After changing the document call `doc.commit("What was done")`. Objects are replaced on undo, so look them up by id.
- New dataclass fields need a default, so that older project files keep opening.

The pictures in the New graph window are made by `packaging/make_thumbs.py`.
