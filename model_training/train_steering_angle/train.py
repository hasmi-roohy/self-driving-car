"""Train the legacy TensorFlow v1 DAVE-2 steering model."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TRAINING_DIR))

import tensorflow.compat.v1 as tf
from tensorflow.compat.v1.train import Saver

import driving_data
import model

tf.disable_v2_behavior()


class DataLogger:
    def __init__(self, log_path):
        self.summary_writer = tf.summary.FileWriter(log_path, graph=tf.get_default_graph())

    def log_summary(self, summary, step):
        self.summary_writer.add_summary(summary, step)

    def close(self):
        self.summary_writer.close()


class Trainer:
    def __init__(self, steering_model, log_dir, logger, l2_norm_const=0.001, learning_rate=1e-4):
        self.log_dir = log_dir
        self.logger = logger
        self.model = steering_model
        self.session = tf.InteractiveSession()
        self.loss, self.train_step = self._build_training(l2_norm_const, learning_rate)
        self.saver = Saver()
        self.merged_summary = tf.summary.merge_all()
        self.session.run(tf.global_variables_initializer())

    def _build_training(self, l2_norm_const, learning_rate):
        train_vars = tf.trainable_variables()
        mse = tf.reduce_mean(tf.square(tf.subtract(self.model.y_, self.model.y)))
        regularisation = tf.add_n([tf.nn.l2_loss(variable) for variable in train_vars])
        loss = mse + regularisation * l2_norm_const
        train_step = tf.train.AdamOptimizer(learning_rate).minimize(loss)
        tf.summary.scalar("loss", loss)
        return loss, train_step

    def train(self, epochs, batch_size):
        for epoch in range(epochs):
            self._train_one_epoch(epoch, batch_size)
            print(f"Epoch {epoch + 1}/{epochs} completed.")

    def _train_one_epoch(self, epoch, batch_size):
        num_batches = driving_data.num_train_images // batch_size
        for batch_index in range(num_batches):
            images, labels = driving_data.LoadTrainBatch(batch_size)
            self.train_step.run(feed_dict={
                self.model.x: images,
                self.model.y_: labels,
                self.model.keep_prob: 0.5,
            })
            if batch_index % 10 == 0:
                self._log_progress(epoch, batch_index, batch_size)
            if batch_index % 100 == 0:
                self._save_checkpoint()

    def _log_progress(self, epoch, step, batch_size):
        images, labels = driving_data.LoadValBatch(batch_size)
        feed = {self.model.x: images, self.model.y_: labels, self.model.keep_prob: 1.0}
        loss_value = self.loss.eval(feed_dict=feed)
        summary = self.merged_summary.eval(feed_dict=feed)
        global_step = epoch * driving_data.num_train_images // batch_size + step
        self.logger.log_summary(summary, global_step)
        print(f"Epoch {epoch + 1}, step {step}, validation loss: {loss_value:.6f}")

    def _save_checkpoint(self):
        os.makedirs(self.log_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.log_dir, "model.ckpt")
        self.saver.save(self.session, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    def close(self):
        self.session.close()
        self.logger.close()


if __name__ == "__main__":
    log_dir = PROJECT_ROOT / "model_training" / "train_steering_angle" / "save"
    logs_path = PROJECT_ROOT / "model_training" / "train_steering_angle" / "logs"
    epochs = 30
    batch_size = 100

    logger = DataLogger(str(logs_path))
    trainer = Trainer(model, str(log_dir), logger)
    try:
        trainer.train(epochs, batch_size)
    finally:
        trainer.close()

    print("Training done. Run TensorBoard with:")
    print("  tensorboard --logdir=model_training/train_steering_angle/logs")
