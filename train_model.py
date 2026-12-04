import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ── Config ──────────────────────────────────────────
DATASET_DIR = "learning_dataset"  # Folder with A/, B/, C/ subfolders
IMG_SIZE    = 224                 # Height & width each image is resized to
BATCH_SIZE  = 32                  # Images processed at once
EPOCHS      = 50                 # How many full passes through the data
NUM_CLASSES = 24                # Number of letter folders (count your subfolders)

# ── Load Data ────────────────────────────────────────
train_dataset = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),  # Resize every image to 224x224 on load
    batch_size=BATCH_SIZE,            # Feed 32 images at a time
    label_mode="categorical",         # Labels as one-hot vectors e.g. [0,0,1,0...]
    validation_split=0.2,             # Reserve 20% for validation
    subset="training",                # This call gets the 80%
    seed=42
)

val_dataset = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    validation_split=0.2,
    subset="validation",              # This call gets the 20%
    seed=42
)

# ── Prepare Pipeline ─────────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_dataset   = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# ── Build Model ──────────────────────────────────────
model = keras.Sequential([

    # Normalize pixel values: 0-255 → 0.0-1.0
    layers.Rescaling(1.0/255, input_shape=(IMG_SIZE, IMG_SIZE, 3)),

    # Block 1 — detect simple edges and lines
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    # Block 2 — detect finger tips and joints
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    # Block 3 — detect full hand structure
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D(),

    # Flatten 3D feature map → 1D list
    layers.Flatten(),

    # Decision layers
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),  # Prevents memorisation

    # Output — one probability per letter
    layers.Dense(NUM_CLASSES, activation="softmax")
])

# Print a summary of the architecture
model.summary()
# ── Compile ──────────────────────────────────────────
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ── Train ────────────────────────────────────────────
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS
)

# ── Save ─────────────────────────────────────────────
model.save("sign_language_model.keras")
print("Model saved to sign_language_model.keras")
