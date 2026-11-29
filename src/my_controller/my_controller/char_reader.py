import os

import numpy as np
import tensorflow as tf

from .segmentation import segment_characters

CHARSET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

MODEL_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'char_cnn.keras')

class CharReader:

    def __init__(self, model_path=MODEL_PATH):
        self.model = tf.keras.models.load_model(model_path)

        # Read the input size from the model itself (64 x 64 if you trained as before)
        self.height = self.model.input_shape[1]
        self.width = self.model.input_shape[2]

        # One dummy prediction now, so the first real board doesn't stall the robot
        dummy = np.zeros((1, self.height, self.width, 1), np.float32)
        self.model(dummy, training=False)

    def read(self, banner):
        """banner: the 600x400 BGR board image from extract_banner.
        Returns the value as a string, or None if no characters were found."""
        chars = segment_characters(banner, None, isTraining=False,
                                   size=self.height)
        if not chars:
            return None

        # Stack the character images, in left-to-right order, into one batch
        images = []
        for key in sorted(chars):
            images.append(chars[key]['image'])
        batch = np.array(images, dtype=np.float32) / 255.0
        batch = batch[..., np.newaxis]          # add the channel axis

        # One forward pass for all characters
        probabilities = self.model(batch, training=False).numpy()
        indices = probabilities.argmax(axis=1)

        letters = []
        for i in indices:
            letters.append(CHARSET[i])
        return ''.join(letters)

