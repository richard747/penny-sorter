# Reference photos

Drop real photos from your rig into one folder per class. The scanner averages
them in with the built-in schematics. Square crops of the coin work best; a
full frame is fine too if the penny is the obvious circle.

```
references/obverse/
references/wheat/
references/memorial/
references/bicentennial/
references/shield/
```

Use at most `classify.max_references_per_class` images per folder (default 6).
For more than that, train a prototype instead:

```bash
python -m pennywatch train --dataset dataset --out models/penny.npz
```

`dataset/` uses the same five folder names. Restart the service after either change.
