# What changed since 2020

The 2020 code was 26 notebooks and four scripts for Python 3.6 to 3.8 and TensorFlow 2. The notebooks are still in `notebooks/2020/` and the full history is in git.

## The same

The networks, the head, the loss, the class weights, the image preparation, the voting, the stacking and the default settings.

## Better

- **One project.** Fifteen notebooks differed only in the name of the network. They are now one training step, used fifteen times. Ten ensemble notebooks are now two functions.
- **Kedro.** The steps are Kedro pipelines, added in December 2026. The 2020 work did not use it. File paths are in one catalog and settings in one file, so the code has neither.
- **Each network runs once.** The notebooks loaded every network again for every ensemble. Predictions are now kept on disk and shared by all ten, and only one network is in memory at a time. A file of predictions remembers the network, image list and crop it was made from, and is refused if any of them changes.
- **Faster images.** The random rotation, shift and zoom is one OpenCV call, not three SciPy calls. Images load on several threads. On an Apple M4, augmenting one 480-pixel image went from 13.7 ms to 2.3 ms compared with a first tidy-up of the code from November 2026.
- **Repeatable.** With a seed, a batch is the same whatever order the threads finish in.
- **Tested.** The tests cover all fifteen networks, the image steps, both ensembles, the whole pipeline on made-up images, and every recorded result against the notebook that printed it.

## Different on purpose

- Keras 3 dropped `ImageDataGenerator`, so its random transform is rewritten here. A test compares its geometry with the SciPy version Keras 2 used. The outermost pixels are blended slightly differently.
- The last training batch is no longer filled up with blank images labelled normal.
- The weight penalty is only on the two layers that learn. On the frozen layers it only added a constant to the loss.
- The notebooks printed "COVID Sensitivity" and "COVID Specificity" from the wrong row, so they described the normal class. The package works them out for COVID-19.
- With small images the pooling window shrinks to fit. At 480 pixels nothing changes.

## Changes to the history

The history from 2020 is kept, with its dates and messages. Email addresses, a university login and an old GitHub username were replaced. A Python environment, editor settings, notebook checkpoints and one spreadsheet that had been committed by accident were taken out.
