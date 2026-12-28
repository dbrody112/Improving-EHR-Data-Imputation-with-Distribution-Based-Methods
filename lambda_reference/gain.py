# coding=utf-8
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''GAIN function.
Date: 2020/02/28
Reference: J. Yoon, J. Jordon, M. van der Schaar, "GAIN: Missing Data 
           Imputation using Generative Adversarial Nets," ICML, 2018.
Paper Link: http://proceedings.mlr.press/v80/yoon18a/yoon18a.pdf
Contact: jsyoon0823@gmail.com
'''

# Necessary packages
#import tensorflow as tf
##IF USING TF 2 use following import to still use TF < 2.0 Functionalities
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import numpy as np
from tqdm import tqdm

from utils import normalization, renormalization, rounding
from utils import xavier_init
from utils import binary_sampler, uniform_sampler, sample_batch_index


def gain (data_x, gain_parameters):
  '''Impute missing values in data_x
  
  Args:
    - data_x: original data with missing values
    - gain_parameters: GAIN network parameters:
      - batch_size: Batch size
      - hint_rate: Hint rate
      - alpha: Hyperparameter
      - iterations: Iterations
      
  Returns:
    - imputed_data: imputed data
  '''
  # Define mask matrix
  data_m = 1-np.isnan(data_x)

  # System parameters
  batch_size = gain_parameters['batch_size']
  hint_rate = gain_parameters['hint_rate']
  alpha = gain_parameters['alpha']
  iterations = gain_parameters['iterations']
  mode = gain_parameters['mode']

  # Validation checkpoint parameters
  validation_rate = gain_parameters.get('validation_rate', 0.10)
  checkpoint_interval = gain_parameters.get('checkpoint_interval', 100)
  validation_seed = gain_parameters.get('validation_seed', 42)

  if not 0 < validation_rate < 1:
      raise ValueError("validation_rate must be between 0 and 1.")

  if checkpoint_interval < 1:
      raise ValueError("checkpoint_interval must be positive.")
  
  # Other parameters
  no, dim = data_x.shape
  
  # Hidden state dimensions
  h_dim = int(dim)

  # Create a fixed validation mask from observed values
  rng = np.random.default_rng(validation_seed)

  observed_positions = np.argwhere(~np.isnan(data_x))

  n_validation = max(
      1,
      int(len(observed_positions) * validation_rate)
  )

  selected = rng.choice(
      len(observed_positions),
      size=n_validation,
      replace=False
  )

  validation_positions = observed_positions[selected]

  validation_mask = np.zeros(data_x.shape, dtype=bool)

  validation_mask[
      validation_positions[:, 0],
      validation_positions[:, 1]
  ] = True

  # Preserve validation ground truth
  validation_truth = data_x[validation_mask].copy()

  # Hide validation entries during training
  training_data = data_x.copy()
  training_data[validation_mask] = np.nan

  # Training mask
  training_m = 1 - np.isnan(training_data)
  
  # Normalization
  norm_data, norm_parameters = normalization(training_data)

  print("\n--- NORMALIZATION CHECK ---")

  print("Input NaNs:", np.isnan(data_x).sum())
  print("Input infinities:", np.isinf(data_x).sum())

  print("Normalized NaNs:", np.isnan(norm_data).sum())
  print("Normalized infinities:", np.isinf(norm_data).sum())

  print("NaN minimum parameters:",
        np.isnan(norm_parameters['min_val']).sum())

  print("NaN maximum parameters:",
        np.isnan(norm_parameters['max_val']).sum())

  print("All-missing columns:",
        np.where(np.isnan(data_x).all(axis=0))[0])

  print("---------------------------\n")
  norm_data_x = np.nan_to_num(
    norm_data,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)
  
  ## GAIN architecture   
  # Input placeholders
  # Data vector
  X = tf.placeholder(tf.float32, shape = [None, dim])
  # Mask vector 
  M = tf.placeholder(tf.float32, shape = [None, dim])
  # Hint vector
  H = tf.placeholder(tf.float32, shape = [None, dim])
  
  # Discriminator variables
  D_W1 = tf.Variable(xavier_init([dim*2, h_dim])) # Data + Hint as inputs
  D_b1 = tf.Variable(tf.zeros(shape = [h_dim]))
  
  D_W2 = tf.Variable(xavier_init([h_dim, h_dim]))
  D_b2 = tf.Variable(tf.zeros(shape = [h_dim]))
  
  D_W3 = tf.Variable(xavier_init([h_dim, dim]))
  D_b3 = tf.Variable(tf.zeros(shape = [dim]))  # Multi-variate outputs
  
  theta_D = [D_W1, D_W2, D_W3, D_b1, D_b2, D_b3]
  
  #Generator variables
  # Data + Mask as inputs (Random noise is in missing components)
  G_W1 = tf.Variable(xavier_init([dim*2, h_dim]))  
  G_b1 = tf.Variable(tf.zeros(shape = [h_dim]))
  
  G_W2 = tf.Variable(xavier_init([h_dim, h_dim]))
  G_b2 = tf.Variable(tf.zeros(shape = [h_dim]))
  
  G_W3 = tf.Variable(xavier_init([h_dim, dim]))
  G_b3 = tf.Variable(tf.zeros(shape = [dim]))
  
  theta_G = [G_W1, G_W2, G_W3, G_b1, G_b2, G_b3]
  
  ## GAIN functions
  # Generator
  def generator(x,m):
    # Concatenate Mask and Data
    inputs = tf.concat(values = [x, m], axis = 1) 
    G_h1 = tf.nn.relu(tf.matmul(inputs, G_W1) + G_b1)
    G_h2 = tf.nn.relu(tf.matmul(G_h1, G_W2) + G_b2)   
    # MinMax normalized output
    G_prob = tf.nn.sigmoid(tf.matmul(G_h2, G_W3) + G_b3) 
    return G_prob
      
  # Discriminator
  def discriminator(x, h):
    # Concatenate Data and Hint
    inputs = tf.concat(values = [x, h], axis = 1) 
    D_h1 = tf.nn.relu(tf.matmul(inputs, D_W1) + D_b1)  
    D_h2 = tf.nn.relu(tf.matmul(D_h1, D_W2) + D_b2)
    D_logit = tf.matmul(D_h2, D_W3) + D_b3
    D_prob = tf.nn.sigmoid(D_logit)
    return D_prob
  
  ## GAIN structure
  # Generator
  G_sample = generator(X, M)
 
  # Combine with observed data
  Hat_X = X * M + G_sample * (1-M)
  
  # Discriminator
  D_prob = discriminator(Hat_X, H)
  minimum = (tf.reduce_min(D_prob))
  length = (tf.math.add(tf.shape(D_prob)[0], tf.shape(D_prob)[1]))
  

  
  
  importance_coefficient = 1.0
  
  D_loss_temp = 0
  G_loss_temp = 0
  
  if mode == 'MIM':
       D_loss_temp = -tf.reduce_mean(M * tf.math.exp(tf.math.multiply(importance_coefficient,(1-D_prob + 1e-8))) \
                                + (1-M) * tf.math.exp(tf.math.multiply(importance_coefficient,(D_prob + 1e-8)))) 
           
        #MIM
           
       G_loss_temp = -tf.reduce_mean((1-M) * tf.math.exp(tf.math.multiply(importance_coefficient,(1-D_prob + 1e-8))))
  else:
      ## GAIN loss
      D_loss_temp = -tf.reduce_mean(M * tf.log(D_prob + 1e-8) \
                                + (1-M) * tf.log(1. - D_prob + 1e-8)) 
  
      G_loss_temp = -tf.reduce_mean((1-M) * tf.log(D_prob + 1e-8))
      
  
  
  MSE_loss = \
  tf.reduce_mean((M * X - M * G_sample)**2) / tf.reduce_mean(M)
  
  D_loss = D_loss_temp
  G_loss = G_loss_temp + alpha * MSE_loss 
  
  ## GAIN solver
  D_solver = tf.train.AdamOptimizer().minimize(D_loss, var_list=theta_D)
  G_solver = tf.train.AdamOptimizer().minimize(G_loss, var_list=theta_G)
  
  ## Iterations
  sess = tf.Session()
  sess.run(tf.global_variables_initializer())

  # Best checkpoint tracking
  best_validation_nrmse = np.inf
  best_iteration = -1
  best_weights = None

  # Save all TensorFlow variables, including optimizer state
  checkpoint_variables = tf.global_variables()

  # Fixed validation noise
  validation_noise = rng.uniform(
      0.0,
      0.01,
      size=(no, dim)
  )

  def calculate_validation_nrmse(predictions):
      """
      Calculate mean feature-level NRMSE using only
      artificially hidden validation entries.
      """

      feature_scores = []

      for col in range(dim):

          mask = validation_mask[:, col]

          if not np.any(mask):
              continue

          truth = data_x[mask, col]
          predicted = predictions[mask, col]

          observed = training_data[
              ~np.isnan(training_data[:, col]),
              col
          ]

          if len(observed) < 2:
              continue

          feature_range = np.max(observed) - np.min(observed)

          if feature_range <= 0:
              continue

          rmse = np.sqrt(
              np.mean((predicted - truth) ** 2)
          )

          score = rmse / feature_range

          if np.isfinite(score):
              feature_scores.append(score)

      if not feature_scores:
          return np.inf

      return float(np.mean(feature_scores))
   
  # Start Iterations
  for it in tqdm(range(iterations)):    
      
    # Sample batch
    
    batch_idx = sample_batch_index(no, batch_size)
    X_mb = norm_data_x[batch_idx, :]  
    M_mb = training_m[batch_idx, :]
    
    # Sample random vectors  
    Z_mb = uniform_sampler(0, 0.01, batch_size, dim) 
    # Sample hint vectors
    H_mb_temp = binary_sampler(hint_rate, batch_size, dim)
    H_mb = M_mb * H_mb_temp
      
    # Combine random vectors with observed vectors
    X_mb = M_mb * X_mb + (1-M_mb) * Z_mb 
      
    _, D_loss_curr = sess.run([D_solver, D_loss_temp], 
                              feed_dict = {M: M_mb, X: X_mb, H: H_mb})
    _, G_loss_curr, MSE_loss_curr = \
    sess.run([G_solver, G_loss_temp, MSE_loss],
             feed_dict = {X: X_mb, M: M_mb, H: H_mb})
    # Stop if training becomes numerically unstable
    if not np.all(
        np.isfinite([D_loss_curr, G_loss_curr, MSE_loss_curr])
    ):
        print(
            f"Non-finite loss detected at iteration {it + 1}.",
            flush=True
        )
        break

    # Evaluate checkpoints periodically
    if (
        (it + 1) % checkpoint_interval == 0
        or it == iterations - 1
    ):

        validation_input = (
            training_m * norm_data_x
            + (1 - training_m) * validation_noise
        )

        predictions = sess.run(
            G_sample,
            feed_dict={
                X: validation_input,
                M: training_m
            }
        )

        if np.all(np.isfinite(predictions)):

            predictions = renormalization(
                predictions,
                norm_parameters
            )

            validation_nrmse = calculate_validation_nrmse(
                predictions
            )

            if validation_nrmse < best_validation_nrmse:

                best_validation_nrmse = validation_nrmse
                best_iteration = it + 1

                best_weights = sess.run(
                    checkpoint_variables
                )

                print(
                    f"New best checkpoint: "
                    f"iteration={best_iteration}, "
                    f"validation NRMSE={best_validation_nrmse:.6f}",
                    flush=True
                )

        if (it + 1) % 1000 == 0:
            print(
                f"Iteration {it + 1}: "
                f"D_loss={D_loss_curr:.6f}, "
                f"G_loss={G_loss_curr:.6f}, "
                f"MSE={MSE_loss_curr:.6f}, "
                f"Best NRMSE={best_validation_nrmse:.6f}",
                flush=True
            )

  # Restore the best validation checkpoint
  if best_weights is None:
      sess.close()
      raise RuntimeError(
          "GAIN failed to produce a valid checkpoint."
      )

  print("\n--- Restoring Best GAIN Checkpoint ---")
  print("Best iteration:", best_iteration)
  print("Best validation NRMSE:", best_validation_nrmse)

  # Restore saved TensorFlow variables
  restore_ops = [
      variable.assign(value)
      for variable, value in zip(
          checkpoint_variables,
          best_weights
      )
  ]

  sess.run(restore_ops)

  print("Best checkpoint restored successfully.")
  ## Return imputed data      
  Z_mb = uniform_sampler(0, 0.01, no, dim) 
  M_mb = data_m
  original_norm_data, _ = normalization(
    data_x,
    norm_parameters
  )

  original_norm_data = np.nan_to_num(
      original_norm_data,
      nan=0.0,
      posinf=0.0,
      neginf=0.0
  )

  X_mb = original_norm_data    
  X_mb = M_mb * X_mb + (1-M_mb) * Z_mb 
      
  imputed_data = sess.run([G_sample], feed_dict = {X: X_mb, M: M_mb})[0]

  print("Restored generator NaNs:", np.isnan(imputed_data).sum())
  print("Restored generator Infs:", np.isinf(imputed_data).sum())
  
  imputed_data = (
    data_m * original_norm_data
    + (1-data_m) * imputed_data
)

  print("After rounding NaNs:", np.isnan(imputed_data).sum())
  print("After rounding Infs:", np.isinf(imputed_data).sum())
  
  # Renormalization
  imputed_data = renormalization(imputed_data, norm_parameters)  

  print("After renormalization NaNs:", np.isnan(imputed_data).sum())
  print("After renormalization Infs:", np.isinf(imputed_data).sum())
  
  # Rounding
  imputed_data = rounding(imputed_data, data_x)  
          
  sess.close()

  if not np.all(np.isfinite(imputed_data)):
      raise RuntimeError(
          "GAIN produced invalid values after checkpoint restoration."
      )

  return imputed_data
