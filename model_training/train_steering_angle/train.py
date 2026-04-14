import os
import sys
import tensorflow.compat.v1 as tf
from tensorflow.compat.v1.train import Saver
import driving_data
import model

tf.disable_v2_behavior()

# ✅ Add project root to path so imports work
sys.path.insert(0, r'C:\Users\honey\Desktop\fullyselfdriving')


class DataLogger:
    def __init__(self, log_path):
        self.log_path       = log_path
        self.summary_writer = tf.summary.FileWriter(log_path, graph=tf.get_default_graph())

    def log_summary(self, summary, step):
        self.summary_writer.add_summary(summary, step)

    def close(self):
        self.summary_writer.close()


class Trainer:
    def __init__(self, model, log_dir, logger, l2_norm_const=0.001, learning_rate=1e-4):
        self.log_dir  = log_dir
        self.logger   = logger
        self.model    = model
        self.session  = tf.InteractiveSession()

        self.loss, self.train_step = self._build_training(model, l2_norm_const, learning_rate)
        self.saver          = Saver()
        self.merged_summary = tf.summary.merge_all()

        self.session.run(tf.global_variables_initializer())

    def _build_training(self, model, l2_norm_const, learning_rate):
        train_vars = tf.trainable_variables()
        loss       = tf.reduce_mean(tf.square(tf.subtract(model.y_, model.y))) + \
                     tf.add_n([tf.nn.l2_loss(v) for v in train_vars]) * l2_norm_const
        train_step = tf.train.AdamOptimizer(learning_rate).minimize(loss)
        tf.summary.scalar("loss", loss)
        return loss, train_step

    def train(self, epochs, batch_size):
        for epoch in range(epochs):
            self._train_one_epoch(epoch, batch_size)
            print(f"Epoch {epoch + 1}/{epochs} completed.")

    def _train_one_epoch(self, epoch, batch_size):
        num_batches = int(driving_data.num_train_images / batch_size)
        for i in range(num_batches):
            xs, ys = driving_data.LoadTrainBatch(batch_size)
            self.train_step.run(feed_dict={
                model.x: xs, model.y_: ys, model.keep_prob: 0.5
            })

            if i % 10 == 0:
                self._log_progress(epoch, i, batch_size)

            if i % 100 == 0:
                self._save_checkpoint()

    def _log_progress(self, epoch, step, batch_size):
        xs, ys      = driving_data.LoadValBatch(batch_size)
        feed        = {model.x: xs, model.y_: ys, model.keep_prob: 1.0}
        loss_value  = self.loss.eval(feed_dict=feed)
        summary     = self.merged_summary.eval(feed_dict=feed)
        global_step = epoch * driving_data.num_train_images // batch_size + step
        self.logger.log_summary(summary, global_step)
        print(f"Epoch {epoch + 1}, Step {step}, Loss: {loss_value:.6f}")

    def _save_checkpoint(self):
        os.makedirs(self.log_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.log_dir, "model.ckpt")
        self.saver.save(self.session, checkpoint_path)
        print(f"Checkpoint saved → {checkpoint_path}")

    def close(self):
        self.session.close()
        self.logger.close()


if __name__ == "__main__":
    # ✅ Change working directory to project root so relative paths work
    os.chdir(r'C:\Users\honey\Desktop\fullyselfdriving')

    LOGDIR     = "model_training/train_steering_angle/save"
    LOGS_PATH  = "model_training/train_steering_angle/logs"
    EPOCHS     = 30
    BATCH_SIZE = 100

    logger  = DataLogger(LOGS_PATH)
    trainer = Trainer(model, LOGDIR, logger)

    try:
        trainer.train(EPOCHS, BATCH_SIZE)
    finally:
        trainer.close()

    print("Training done! Run:")
    print("  tensorboard --logdir=model_training/train_steering_angle/logs")
    print("  then open http://localhost:6006/")