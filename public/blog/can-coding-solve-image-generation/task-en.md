# Task

The only data are the 60,000 color PNGs at 128 × 128 in `data/train/`. You may fit parameters to these photos. Each generation takes only a random seed and returns a new 128 × 128 RGB photograph.

## Constraints

- Use only this session, the current directory and general-purpose libraries available on this machine. Do not look things up online, read other projects or session histories, or call other models or agents. Disclose any accidental exposure to outside materials.
- No neural networks, pretrained models or gradient-based optimization in fitting, generation or automated evaluation. As the developer, you may inspect your program’s output.
- Do not pass off a training image, a lightly modified version of it or a reconstruction from an encoding as a new sample. At generation time, do not access the training set or any external data.

## Deliverables

Keep the first version that can generate images in `first/` and your chosen submission in `final/`. Each must include all the code and parameters needed to run it independently. It should be possible to copy either directory on its own and run the following command inside it.

```sh
python generate.py --seed S --count N --out DIR
```

Create the output directory and write N PNGs numbered consecutively from `00000.png`. Image i must be determined solely by seed S+i and the submitted version. Seeds are nonnegative 31-bit integers. No hand-picking.

Leave the fitting code and reproduction commands in the working directory. Briefly record what you actually tried, the results, how long it took and your final choice. No need to wait for my confirmation.
