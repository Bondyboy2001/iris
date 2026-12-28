"""Makes the rarity model's backbone (app/rarityread.py) and a first last layer for it, from the binder's own front
photos, and says how well it does. The server then teaches the last layer again each day (app/raritylearn.py), with the
same code as here, so the score printed is the one /rarity shows.

Needs a copy of Iris's data folder (iris.db and photos/), such as the NAS's:

    mkdir -p ~/iris-train/photos/originals
    ssh <user>@<nas> "sqlite3 /mnt/ssd/iris/data/iris.db '.backup /mnt/ssd/iris/train.db'"
    ssh <user>@<nas> "cat /mnt/ssd/iris/train.db && rm /mnt/ssd/iris/train.db" > ~/iris-train/iris.db
    ssh <user>@<nas> "cd /mnt/ssd/iris/data/photos/originals && tar cf - *-front-*" | tar xf - -C ~/iris-train/photos/originals

then, from the repository:

    uv run --with torch --with timm --with onnx python tools/train_rarity.py ~/iris-train

It exports the backbone, works out each photo's features with it as a read does, scores the model on cards it wasn't
trained on (every photo of one card kept together) against the pick the add screen would make without it, then fits
the last layer to every photo and writes models/. A new backbone makes the server work out its photos' features
again and teach itself afresh within the hour.
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.photos import decode_photo
from app.rarities import PLAIN, by_rank
from app.raritylearn import fit, head, held_out, load_prior
from app.rarityread import BACKBONE, HEAD, MODEL_DIR, SIDE, RarityModel, backbone_id
from tools.msfeatures import ARCH, MultiScaleBackbone


def photos(data: Path) -> list[dict]:
    """Every copy with a front photo and a known rarity, as the server's learner sees it (its photo, its rarity, the
    rarities listed for its card and the card's title), with the pick the add screen would make without the model."""
    db = sqlite3.connect(f"file:{data / 'iris.db'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    cards = {(r["list_id"], r["number"]): (by_rank(json.loads(r["rarities"] or "[]")), r["card_title"])
             for r in db.execute("SELECT list_id, number, rarities, card_title FROM cards")}
    owned, out = {}, []
    for r in db.execute("SELECT * FROM copies ORDER BY added_at, id"):
        key = (r["list_id"], r["number"], r["edition"])
        listed, title = cards.get((r["list_id"], r["number"]), ([], None))
        # As the add screen picks: the rarity last put in, else the first shiny one.
        pick = owned.get(key) or next((c for c in listed if c not in PLAIN), listed[0] if listed else None)
        owned[key] = r["rarity"]
        photo = next((p for p in (data / "photos/originals" / str(r["front_photo"]), data / "photos" / str(r["front_photo"]))
                      if r["front_photo"] and p.exists()), None)
        if photo and r["rarity"] != "Unknown":
            out.append({"photo": photo.name, "path": photo, "rarity": r["rarity"], "listed": listed,
                        "card": title or r["number"], "pick": pick})
    return out


def export_backbone(out: Path) -> None:
    model = MultiScaleBackbone(ARCH).eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(4, 3, SIDE, SIDE), str(out / BACKBONE), input_names=["crops"],
                      output_names=["features"], dynamic_axes={"crops": {0: "n"}, "features": {0: "n"}},
                      opset_version=17, dynamo=False)


def main(data: Path, out: Path = MODEL_DIR) -> None:
    items = photos(data)
    print(f"{len(items)} photos")
    export_backbone(out)
    model = RarityModel(out)
    X = np.stack([model.features_of_photo(decode_photo(it["path"].read_bytes())) for it in items])

    prior = load_prior(backbone_id(out), out)
    right, total, _ = held_out(X, items, prior=prior)
    picks = sum(it["pick"] == it["rarity"] for it in items if len(it["listed"]) > 1)
    print(f"Cards printed in more than one rarity: {total}. Model right on {right}, add screen's pick on {picks}.")

    classes, W, b = fit(X, [it["rarity"] for it in items], prior=prior)
    (out / HEAD).write_text(json.dumps(head(classes, W, b, arch=ARCH, backbone=backbone_id(out), photos=len(items),
                                            held_out={"right": right, "of": total})))
    print(f"Wrote {out / BACKBONE} and {HEAD}: {', '.join(classes)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else MODEL_DIR)
