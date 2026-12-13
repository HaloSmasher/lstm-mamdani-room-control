# Room energy optimization

Code for a room-level controller that forecasts occupancy with an LSTM and turns that forecast into setpoints with a Mamdani fuzzy system. HVAC, lights, and plugs are the three outputs. The same test period is also run with a fixed schedule, a PID controller, and the fuzzy system on its own, with no forecast.

The dataset is `data/apartment_iot_12m.csv`. Readings are every 15 minutes. Room names are strings (`Living_Room`, `Bedroom_1`, and so on). The split is chronological: 70% train, 15% validation, 15% test. Nothing is shuffled.

## Setup

Python 3.11.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux the activate script is `.venv/bin/activate`.

## Run the comparison

```
python main.py --epochs 50
```

`--epochs` is only the cap for training. Early stopping still applies. If `models/lstm_occupancy.pt` is already there, training is skipped and that file is loaded.

When it finishes, `results/` also has the comparison figures. The test-split table is `results/metrics_summary.csv` in this repository. Checkpoints, ONNX files, and the other result files stay local.

## Replay one room

```
python launch_controller.py
```

This opens a window and steps through the test split. One second on the timer is one 15-minute sample. Indoor temperature is the simulated room. Occupancy and outdoor temperature come from the csv.

The window reads `models/lstm_occupancy.onnx` and `models/indoor_scaler.npz`. Those files are local. The first run also builds `models/fis_centroid.npz`.

Play, pause, and step are in the window. Status, devices, temperature, a short log, and the running cost J are on the same screen. The controller menu switches between LSTM-Mamdani, the fixed schedule, PID, and the fuzzy-only case.
