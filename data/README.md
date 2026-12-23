# Data
Download LOL from https://daooshee.github.io/BMVC2018website/ and follow its terms.
Do not commit the dataset. Expected evaluation layout:

```
data/LOL/eval15/low/<filename>.png
data/LOL/eval15/high/<filename>.png
```

Each low/high pair must have the same filename and dimensions. Adapt command paths if your extracted folders differ. `python demo.py` creates a separate synthetic example under `data/demo/`; these generated inputs are ignored by Git.
