# Folio | Book rating prediction

AI-generated reference implementation for the supplied Python Machine Learning brief. Read GROUP_REVIEW.md before using this material for assessment. The GitHub destination supplied for this project is https://github.com/Deoalester/Book-rating-prediction- .

## Run locally

Extract the entire folder, open a terminal there and use Python 3.12. Create a virtual environment with `python -m venv .venv`. Activate it using `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` in Bash.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

Open http://127.0.0.1:8000 in a browser. Stop the local development server with Ctrl+C. Load only trusted joblib files. The packaged model can be rebuilt with train.py before launching the server.

Enter The Known World, Edward P. Jones, Amistad, eng, 2006 and 388 in order. Select Predict rating. The expected result is 3.94 stars. Expand Live prediction card to view the image used in the demonstration. Separate multiple contributors with a slash. Use 0 for an unknown page count.

## Reproduce the analysis

Run `python train.py > analysis.txt` from this folder. This overwrites rating.joblib, metrics.json, test_predictions.csv and distributions.png. Restart the server after training. Run `python -m unittest -v` to compare saved predictions and scores and check invalid inputs, unknown authors and title separation.

- books.csv is the original input. The Python script repairs four author fields and removes 26 invalid targets.
- features.py implements shared preprocessing. train.py compares six configurations using five grouped folds and selects by mean absolute error. The test set is excluded from fitting.
- Linear SVR achieved test MAE 0.1772, RMSE 0.2461 and R² 0.2715. New authors and low-count books are harder to estimate.
- app.py serves index.html and JSON POST /predict. preview.py renders the optional live image. The server binds to loopback only.
- With the app running, use a second terminal and run `python demo.py` with FFmpeg on PATH to regenerate demo.mp4 and demo.png from HTTP responses. The clip is a generated sequence of live card frames. Record your own browser session for assessment.
- Run `python report.py` to regenerate the six-page PDF. The prose, example, UI error summary and tests refer to the original experiment. Update them if changing the dataset or model.

## GitHub

The project is published on the main branch. Clone the repository to reproduce the experiment. Check course rules before sharing your own changes.
