using NumSharp;
using System;
using NumSharp;
using Tensorflow;
using Tensorflow.Keras.Utils;
using Tensorflow.Keras.Datasets;
using static Tensorflow.Binding;
using static Tensorflow.KerasApi;

// Set environment  
tf.compat.v1.disable_eager_execution();

// Load MNIST dataset  
Console.WriteLine("Loading MNIST dataset...");
var ((x_train, y_train), (x_test, y_test)) = keras.datasets.mnist.load_data();

// Normalize and reshape  
//x_train = x_train.reshape(x_train.shape[0], 28, 28, 1) / 255.0;
//x_test = x_test.reshape(x_test.shape[0], 28, 28, 1) / 255.0;

// Convert labels to one-hot  
y_train = np_utils.to_categorical(y_train, 10);
y_test = np_utils.to_categorical(y_test, 10);

Console.WriteLine("Building model...");

// Build model  
var model = keras.Sequential(); // Corrected: Use `keras.Sequential()` instead of `keras.models.Sequential()`
                                // Corrected Conv2D layer initialization by removing the 'input_shape' parameter
model.add(keras.layers.Conv2D(32, kernel_size: (3, 3), activation: "relu"));
model.add(keras.layers.InputLayer(input_shape: (28, 28, 1)));
model.add(keras.layers.Conv2D(32, kernel_size: (3, 3), activation: "relu",
    input_shape: (28, 28, 1)));
model.add(keras.layers.MaxPooling2D(pool_size: (2, 2)));
model.add(keras.layers.Flatten());
model.add(keras.layers.Dense(128, activation: "relu"));
model.add(keras.layers.Dense(10, activation: "softmax"));

// Compile model  
model.compile(optimizer: keras.optimizers.Adam(),
              loss: "categorical_crossentropy",
              metrics: new[] { "accuracy" });

Console.WriteLine("Training model...");
model.fit(x_train, y_train, batch_size: 128, epochs: 3, validation_split: 0.1);

Console.WriteLine("Evaluating model...");
var results = model.evaluate(x_test, y_test);
Console.WriteLine($"Test Loss: {results[0]}, Test Accuracy: {results[1]}");
