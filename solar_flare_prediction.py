import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")


# Load the data with specified bcolumn classes
solar_flare = pd.read_csv("Dataset/hessi.solar.flare.2002to2016.csv", parse_dates=["start.date"], 
                          dtype={"energy.kev": "category", "total.counts": "float64", "active.region.ar": "category"})
solar_flare.head()



solar_flare['start.date'] = solar_flare['start.date'].dt.strftime('%Y-%m-%d')


solar_flare['start_datetime'] = pd.to_datetime(solar_flare['start.date'] + ' ' + solar_flare['peak'])
solar_flare['start_datetime']


# Set 'start_datetime' as the index of the DataFrame
solar_flare.set_index('start_datetime', inplace=True)



# Drop the specified columns from the 'solar_flare' DataFrame
columns_to_drop = ['start.date', 'start.time', 'peak', 'end']
solar_flare = solar_flare.drop(columns=columns_to_drop)

solar_flare


solar_flare.info()


solar_flare.describe()



duplicates_count = solar_flare['flare'].duplicated(keep=False).sum()

value_counts = solar_flare['flare'].value_counts()

duplicates = value_counts[value_counts>1]
print(duplicates)
print(f"Number of duplicates in the 'flare' column: {len(duplicates)}")




print("Length of dataframe before dropping duplicates: ", len(solar_flare))
solar_flare = solar_flare.drop_duplicates(subset='flare')
print("Length of dataframe after dropping duplicates: ", len(solar_flare))




import matplotlib.pyplot as plt

# Plot the time series data for 'peak.c/s' and 'total.counts'
plt.figure(figsize=(12, 6))
plt.plot(solar_flare.index, solar_flare['peak.c/s'], label='Peak Count Rate')
plt.title('Solar Flare Time Series')
plt.xlabel('Time')
plt.ylabel('Peak.c/s')
plt.legend()
plt.grid(True)
plt.show()



import matplotlib.pyplot as plt

# Plot the time series data for 'peak.c/s' and 'total.counts'
plt.figure(figsize=(12, 6))
plt.plot(solar_flare.index, solar_flare['total.counts'], label='Total Counts')
plt.title('Solar Flare Time Series')
plt.xlabel('Time')
plt.ylabel('Total counts')
plt.legend()
plt.grid(True)
plt.show()




import matplotlib.pyplot as plt

# Histogram of energy.keV
plt.figure(figsize=(10, 6))
plt.hist(solar_flare['energy.kev'], bins=20, color='blue', alpha=0.7)
plt.title('Distribution of Energy Levels (energy.keV)')
plt.xlabel('Energy Levels (keV)')
plt.ylabel('Frequency')
plt.grid(True)
plt.show()

# Time Series Plot of energy.keV
plt.figure(figsize=(12, 6))
plt.plot(solar_flare.index, solar_flare['energy.kev'], color='green')
plt.title('Energy Levels Over Time (energy.keV)')
plt.xlabel('Time')
plt.ylabel('Energy Levels (keV)')
plt.grid(True)
plt.show()

# Box Plot
plt.figure(figsize=(10, 6))
sns.violinplot(data=solar_flare, x='energy.kev', y='flare', fill='gold')
plt.title('Solar Flares vs. Energy (KiloElectronVolt)')
plt.xlabel('Energy (KiloElectronVolt)')
plt.ylabel('Count of Flares (log)')
plt.xticks(rotation=90)
plt.show()


solar_flare = solar_flare.iloc[:, :9]
solar_flare


import pandas as pd

# Assuming df is your DataFrame with the mentioned variables
correlation_matrix = solar_flare[['duration.s', 'peak.c/s', 'total.counts', 'x.pos.asec', 'y.pos.asec', 'radial']].corr()

# Visualize the correlation matrix
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.show()







from statsmodels.stats.outliers_influence import variance_inflation_factor

# Create a DataFrame with the variables of interest
X = solar_flare[['duration.s', 'peak.c/s', 'total.counts', 'x.pos.asec', 'y.pos.asec', 'radial']]

# Add a constant for the intercept term
X['intercept'] = 1

# Calculate VIF for each variable
vif_data = pd.DataFrame()
vif_data["Variable"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

# Display the VIF values
print(vif_data)

# Find the variable with the highest VIF
variable_with_highest_vif = vif_data.loc[vif_data['VIF'].idxmax()]

# Display the variable with the highest VIF
print("Variable with the highest VIF:")
print(variable_with_highest_vif)




from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier

# Assuming y is your target variable
X = solar_flare[['duration.s', 'peak.c/s', 'total.counts', 'x.pos.asec', 'y.pos.asec', 'radial']]
y = solar_flare['energy.kev']

# Use RandomForestRegressor for feature selection
model = RandomForestClassifier()
rfe = RFE(model, n_features_to_select=4)
fit = rfe.fit(X, y)

# Display the selected features
selected_features = X.columns[fit.support_]
print("Selected Features:", selected_features)



results=[]



import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Extract the feature you want to forecast (e.g., 'peak.c/s')
target_feature = 'peak.c/s'

# Extract the target time series data
target_data = solar_flare[target_feature].values

# Normalize the data
scaler = MinMaxScaler()
target_data = scaler.fit_transform(target_data.reshape(-1, 1))

# Create sequences and corresponding target values
look_back = 10  # Number of previous time steps to use for prediction
X, y = [], []

for i in range(len(target_data) - look_back):
    X.append(target_data[i:i + look_back])
    y.append(target_data[i + look_back])

X, y = np.array(X), np.array(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# Build the LSTM model
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(look_back, 1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), verbose=2)

# Evaluate the model
test_predictions = model.predict(X_test)
test_predictions = scaler.inverse_transform(test_predictions)





from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Calculate regression metrics
mae = mean_absolute_error(y_test, test_predictions)
mse = mean_squared_error(y_test, test_predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, test_predictions)

# Print the metrics
print(f'Mean Absolute Error (MAE): {mae:.2f}')
print(f'Mean Squared Error (MSE): {mse:.2f}')
print(f'Root Mean Squared Error (RMSE): {rmse:.2f}')
print(f'R-squared (R²): {r2:.2f}')




model_name="LSTM 2002-2016"
epochs=10
batch_size=64
recurrent_dropout=0.0




import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Input
from tensorflow.keras.layers import concatenate
from tensorflow.keras.models import Model

# Assuming 'energy.keV' is a column with categorical data
categories = solar_flare['energy.kev'].values

# Encode the categories
label_encoder = LabelEncoder()
categories_encoded = label_encoder.fit_transform(categories)

      
data_duration = np.array(solar_flare['duration.s'])
data_peak = np.array(solar_flare['peak.c/s'])
data_counts = np.array(solar_flare['total.counts'])
data_radial = np.array(solar_flare['radial'])

# Define the sequence length (number of previous categories to consider)
sequence_length = 10

# Create sequences and labels
X_sequences, y_sequences = [], []

X = np.stack((data_duration, data_peak, data_counts, data_radial), axis=-1)
X = X.astype('float32')


# Use StandardScaler to scale your input data
scaler = StandardScaler()
X = scaler.fit_transform(X)

y = categories_encoded

print(X)

for i in range(len(X) - sequence_length):
    X_sequences.append(X[i:i + sequence_length])
    y_sequences.append(y[i + sequence_length])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

# Split the data into training and testing sets
train_size = int(0.8 * len(X_sequences))
X_train, X_test = X_sequences[:train_size], X_sequences[train_size:]
y_train, y_test = y_sequences[:train_size], y_sequences[train_size:]


input_layer = Input(shape=(sequence_length, X_sequences.shape[2]))
lstm_layer = LSTM(50)(input_layer)

output_layer = Dense(len(np.unique(categories_encoded)), activation='softmax')(lstm_layer)

model = Model(inputs=input_layer, outputs=output_layer)

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Implement learning rate scheduler
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Implement early stopping to prevent overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), callbacks=[lr_scheduler, early_stopping])

# Plot training history
plt.figure(figsize=(12, 6))

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.show()

# Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')





# Load the data with specified bcolumn classes
solar_flare = pd.read_csv("Dataset/hessi.solar.flare.UP_To_2018.csv", parse_dates=["start.date"], 
                          dtype={"energy.kev": "category", "total.counts": "float64", "active.region.ar": "category"})
solar_flare.head()




solar_flare['start.date'] = solar_flare['start.date'].dt.strftime('%Y-%m-%d')



solar_flare['start_datetime'] = pd.to_datetime(solar_flare['start.date'] + ' ' + solar_flare['peak'])
solar_flare['start_datetime']



# Set 'start_datetime' as the index of the DataFrame
solar_flare.set_index('start_datetime', inplace=True)



# Drop the specified columns from the 'solar_flare' DataFrame
columns_to_drop = ['start.date', 'start.time', 'peak', 'end']
solar_flare = solar_flare.drop(columns=columns_to_drop)

solar_flare



solar_flare.info()



solar_flare.describe()




duplicates_count = solar_flare['flare'].duplicated(keep=False).sum()

value_counts = solar_flare['flare'].value_counts()

duplicates = value_counts[value_counts>1]
print(duplicates)
print(f"Number of duplicates in the 'flare' column: {len(duplicates)}")




print("Length of dataframe before dropping duplicates: ", len(solar_flare))
solar_flare = solar_flare.drop_duplicates(subset='flare')
print("Length of dataframe after dropping duplicates: ", len(solar_flare))





# Filter data for the years 2017 and 2018
solar_flare[solar_flare.index.year == year_to_extract]
new_solar_flare = solar_flare[(solar_flare.index.year == 2017) | (solar_flare.index.year == 2018)]


new_solar_flare








# Assuming 'energy.keV' is a column with categorical data in the new data (2017-2018)
new_data_categories = new_solar_flare['energy.kev'].values

# Encode the categories for the new data using the same label encoder
new_categories_encoded = label_encoder.transform(new_data_categories)

# Assuming the other features in the new data have the same column names
new_data_duration = np.array(new_solar_flare['duration.s'])
new_data_peak = np.array(new_solar_flare['peak.c/s'])
new_data_counts = np.array(new_solar_flare['total.counts'])
new_data_radial = np.array(new_solar_flare['radial'])

# Create sequences and labels for the new data
new_X_sequences, new_y_sequences = [], []

new_X = np.stack((new_data_duration, new_data_peak, new_data_counts, new_data_radial), axis=-1)
new_X = new_X.astype('float32')

# Use the same StandardScaler to scale your input data
new_X = scaler.transform(new_X)

new_y = new_categories_encoded

for i in range(len(new_X) - sequence_length):
    new_X_sequences.append(new_X[i:i + sequence_length])
    new_y_sequences.append(new_y[i + sequence_length])

new_X_sequences = np.array(new_X_sequences)
new_y_sequences = np.array(new_y_sequences)

# Evaluate the model on the new data
new_test_loss, new_test_accuracy = model.evaluate(new_X_sequences, new_y_sequences)
print(f'New Test Accuracy: {new_test_accuracy * 100:.2f}%')






from sklearn.metrics import precision_score, recall_score, f1_score


# Evaluate the model on the new data
new_test_predictions = model.predict(new_X_sequences)
new_test_predictions_classes = np.argmax(new_test_predictions, axis=1)

precision = precision_score(new_y_sequences, new_test_predictions_classes, average='weighted')
recall = recall_score(new_y_sequences, new_test_predictions_classes, average='weighted')
f1 = f1_score(new_y_sequences, new_test_predictions_classes, average='weighted')

print(f'Precision: {precision * 100:.2f}%')
print(f'Recall: {recall * 100:.2f}%')
print(f'F1 Score: {f1 * 100:.2f}%')






model_name="LSTM + GRU 2002-2016"
epochs=10
batch_size=64
recurrent_dropout=0.0






import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Input
from tensorflow.keras.layers import concatenate
from tensorflow.keras.models import Model

# Assuming 'energy.keV' is a column with categorical data
categories = solar_flare['energy.kev'].values

# Encode the categories
label_encoder = LabelEncoder()
categories_encoded = label_encoder.fit_transform(categories)

      
data_duration = np.array(solar_flare['duration.s'])
data_peak = np.array(solar_flare['peak.c/s'])
data_counts = np.array(solar_flare['total.counts'])
data_radial = np.array(solar_flare['radial'])

# Define the sequence length (number of previous categories to consider)
sequence_length = 10

# Create sequences and labels
X_sequences, y_sequences = [], []

X = np.stack((data_duration, data_peak, data_counts, data_radial), axis=-1)
X = X.astype('float32')


# Use StandardScaler to scale your input data
scaler = StandardScaler()
X = scaler.fit_transform(X)

y = categories_encoded

print(X)

for i in range(len(X) - sequence_length):
    X_sequences.append(X[i:i + sequence_length])
    y_sequences.append(y[i + sequence_length])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

# Split the data into training and testing sets
train_size = int(0.8 * len(X_sequences))
X_train, X_test = X_sequences[:train_size], X_sequences[train_size:]
y_train, y_test = y_sequences[:train_size], y_sequences[train_size:]


# Create an LSTM and a GRU model in parallel
input_layer = Input(shape=(sequence_length, X_sequences.shape[2]))
lstm_layer = LSTM(50)(input_layer)
gru_layer = GRU(50)(input_layer)

# Combine the LSTM and GRU outputs
combined = concatenate([lstm_layer, gru_layer], axis=-1)

output_layer = Dense(len(np.unique(categories_encoded)), activation='softmax')(combined)

model = Model(inputs=input_layer, outputs=output_layer)

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Implement learning rate scheduler
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Implement early stopping to prevent overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), callbacks=[lr_scheduler, early_stopping])

# Plot training history
plt.figure(figsize=(12, 6))

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.show()

# Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')





results.append([model_name, sequence_length, recurrent_dropout, epochs, batch_size, f'{test_accuracy * 100:.2f}%'])





results




# Assuming 'energy.keV' is a column with categorical data in the new data (2017-2018)
new_data_categories = new_solar_flare['energy.kev'].values

# Encode the categories for the new data using the same label encoder
new_categories_encoded = label_encoder.transform(new_data_categories)

# Assuming the other features in the new data have the same column names
new_data_duration = np.array(new_solar_flare['duration.s'])
new_data_peak = np.array(new_solar_flare['peak.c/s'])
new_data_counts = np.array(new_solar_flare['total.counts'])
new_data_radial = np.array(new_solar_flare['radial'])

# Create sequences and labels for the new data
new_X_sequences, new_y_sequences = [], []

new_X = np.stack((new_data_duration, new_data_peak, new_data_counts, new_data_radial), axis=-1)
new_X = new_X.astype('float32')

# Use the same StandardScaler to scale your input data
new_X = scaler.transform(new_X)

new_y = new_categories_encoded

for i in range(len(new_X) - sequence_length):
    new_X_sequences.append(new_X[i:i + sequence_length])
    new_y_sequences.append(new_y[i + sequence_length])

new_X_sequences = np.array(new_X_sequences)
new_y_sequences = np.array(new_y_sequences)

# Evaluate the model on the new data
new_test_loss, new_test_accuracy = model.evaluate(new_X_sequences, new_y_sequences)
print(f'New Test Accuracy: {new_test_accuracy * 100:.2f}%')





from sklearn.metrics import precision_score, recall_score, f1_score


# Evaluate the model on the new data
new_test_predictions = model.predict(new_X_sequences)
new_test_predictions_classes = np.argmax(new_test_predictions, axis=1)

precision = precision_score(new_y_sequences, new_test_predictions_classes, average='weighted')
recall = recall_score(new_y_sequences, new_test_predictions_classes, average='weighted')
f1 = f1_score(new_y_sequences, new_test_predictions_classes, average='weighted')

print(f'Precision: {precision * 100:.2f}%')
print(f'Recall: {recall * 100:.2f}%')
print(f'F1 Score: {f1 * 100:.2f}%')




import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, GRU, Dense, Input, concatenate
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping

# Assuming 'energy.keV' is a column with categorical data
categories = solar_flare['energy.kev'].values

# Encode the categories
label_encoder = LabelEncoder()
categories_encoded = label_encoder.fit_transform(categories)

data_duration = np.array(solar_flare['duration.s'])
data_peak = np.array(solar_flare['peak.c/s'])
data_counts = np.array(solar_flare['total.counts'])
data_radial = np.array(solar_flare['radial'])

# Define the sequence length (number of previous categories to consider)
sequence_length = 10

# Create sequences and labels
X_sequences, y_sequences = [], []

X = np.stack((data_duration, data_peak, data_counts, data_radial), axis=-1)
X = X.astype('float32')


# Use StandardScaler to scale your input data
scaler = StandardScaler()
X = scaler.fit_transform(X)

y = categories_encoded

for i in range(len(X) - sequence_length):
    X_sequences.append(X[i:i + sequence_length])
    y_sequences.append(y[i + sequence_length])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

# Split the data into training and testing sets
train_size = int(0.8 * len(X_sequences))
X_train, X_test = X_sequences[:train_size], X_sequences[train_size:]
y_train, y_test = y_sequences[:train_size], y_sequences[train_size:]

# Define a list of recurrent dropout values to try
recurrent_dropout_values = [0.0, 0.2, 0.4, 0.6, 0.8]

for dropout_value in recurrent_dropout_values:
    # Create an LSTM and a GRU model in parallel
    input_layer = Input(shape=(sequence_length, X_sequences.shape[2]))
    lstm_layer = LSTM(50, recurrent_dropout=dropout_value)(input_layer)
    gru_layer = GRU(50, recurrent_dropout=dropout_value)(input_layer)

    # Combine the LSTM and GRU outputs
    combined = concatenate([lstm_layer, gru_layer], axis=-1)

    output_layer = Dense(len(np.unique(categories_encoded)), activation='softmax')(combined)

    model = Model(inputs=input_layer, outputs=output_layer)

    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Implement learning rate scheduler
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

    # Implement early stopping to prevent overfitting
    early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # Train the model
    history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), callbacks=[lr_scheduler, early_stopping])

    # Plot training history
    plt.figure(figsize=(12, 6))

    # Plot training & validation loss values
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Model loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(['Train', 'Validation'], loc='upper left')

    plt.tight_layout()
    plt.show()

    # Evaluate the model
    test_loss, test_accuracy = model.evaluate(X_test, y_test)
    print(f'Recurrent Dropout: {dropout_value}, Test Accuracy: {test_accuracy * 100:.2f}%')





model_name="LSTM + GRU 2002-2016 with recurrent_dropout"
epochs=10
batch_size=64
recurrent_dropout=0.9





import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Input
from tensorflow.keras.layers import concatenate
from tensorflow.keras.models import Model

# Assuming 'energy.keV' is a column with categorical data
categories = solar_flare['energy.kev'].values

# Encode the categories
label_encoder = LabelEncoder()
categories_encoded = label_encoder.fit_transform(categories)

      
data_duration = np.array(solar_flare['duration.s'])
data_peak = np.array(solar_flare['peak.c/s'])
data_counts = np.array(solar_flare['total.counts'])
data_radial = np.array(solar_flare['radial'])

# Define the sequence length (number of previous categories to consider)
sequence_length = 10

# Create sequences and labels
X_sequences, y_sequences = [], []

X = np.stack((data_duration, data_peak, data_counts, data_radial), axis=-1)
X = X.astype('float32')

# Use StandardScaler to scale your input data
scaler = StandardScaler()
X = scaler.fit_transform(X)

y = categories_encoded

print(X)

for i in range(len(X) - sequence_length):
    X_sequences.append(X[i:i + sequence_length])
    y_sequences.append(y[i + sequence_length])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

# Split the data into training and testing sets
train_size = int(0.8 * len(X_sequences))
X_train, X_test = X_sequences[:train_size], X_sequences[train_size:]
y_train, y_test = y_sequences[:train_size], y_sequences[train_size:]


# Create an LSTM and a GRU model in parallel
input_layer = Input(shape=(sequence_length, X_sequences.shape[2]))
lstm_layer = LSTM(50)(input_layer)
gru_layer = GRU(50, recurrent_dropout=0.9)(input_layer)

# Combine the LSTM and GRU outputs
combined = concatenate([lstm_layer, gru_layer], axis=-1)

output_layer = Dense(len(np.unique(categories_encoded)), activation='softmax')(combined)

bestmodel = Model(inputs=input_layer, outputs=output_layer)

bestmodel.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Implement learning rate scheduler
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Implement early stopping to prevent overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = bestmodel.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), callbacks=[lr_scheduler, early_stopping])

# Plot training history
plt.figure(figsize=(12, 6))

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.show()

# Evaluate the model
test_loss, test_accuracy = bestmodel.evaluate(X_test, y_test)
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')





results.append([model_name, sequence_length, recurrent_dropout, epochs, batch_size, f'{test_accuracy * 100:.2f}%'])







# Assuming 'energy.keV' is a column with categorical data in the new data (2017-2018)
new_data_categories = new_solar_flare['energy.kev'].values

# Encode the categories for the new data using the same label encoder
new_categories_encoded = label_encoder.transform(new_data_categories)

# Assuming the other features in the new data have the same column names
new_data_duration = np.array(new_solar_flare['duration.s'])
new_data_peak = np.array(new_solar_flare['peak.c/s'])
new_data_counts = np.array(new_solar_flare['total.counts'])
new_data_radial = np.array(new_solar_flare['radial'])

# Create sequences and labels for the new data
new_X_sequences, new_y_sequences = [], []

new_X = np.stack((new_data_duration, new_data_peak, new_data_counts, new_data_radial), axis=-1)
new_X = new_X.astype('float32')

# Use the same StandardScaler to scale your input data
new_X = scaler.transform(new_X)

new_y = new_categories_encoded

for i in range(len(new_X) - sequence_length):
    new_X_sequences.append(new_X[i:i + sequence_length])
    new_y_sequences.append(new_y[i + sequence_length])

new_X_sequences = np.array(new_X_sequences)
new_y_sequences = np.array(new_y_sequences)

# Evaluate the model on the new data
new_test_loss, new_test_accuracy = bestmodel.evaluate(new_X_sequences, new_y_sequences)
print(f'New Test Accuracy: {new_test_accuracy * 100:.2f}%')





from sklearn.metrics import precision_score, recall_score, f1_score


# Evaluate the model on the new data
new_test_predictions = bestmodel.predict(new_X_sequences)
new_test_predictions_classes = np.argmax(new_test_predictions, axis=1)

precision = precision_score(new_y_sequences, new_test_predictions_classes, average='weighted')
recall = recall_score(new_y_sequences, new_test_predictions_classes, average='weighted')
f1 = f1_score(new_y_sequences, new_test_predictions_classes, average='weighted')

print(f'Precision: {precision * 100:.2f}%')
print(f'Recall: {recall * 100:.2f}%')
print(f'F1 Score: {f1 * 100:.2f}%')





# Extract data for the year 2012
year_to_extract = 2012
solar_flare_for_2012 =  solar_flare[solar_flare.index.year == year_to_extract]

solar_flare_for_2012




model_name="LSTM + GRU 2012 with recurrent_dropout"
epochs=10
batch_size=64
recurrent_dropout=0.9




import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Input
from tensorflow.keras.layers import concatenate
from tensorflow.keras.models import Model

# Assuming 'energy.keV' is a column with categorical data
categories = solar_flare_for_2012['energy.kev'].values

# Encode the categories
label_encoder = LabelEncoder()
categories_encoded = label_encoder.fit_transform(categories)

      
data_duration = np.array(solar_flare_for_2012['duration.s'])
data_peak = np.array(solar_flare_for_2012['peak.c/s'])
data_counts = np.array(solar_flare_for_2012['total.counts'])
data_radial = np.array(solar_flare_for_2012['radial'])

# Define the sequence length (number of previous categories to consider)
sequence_length = 5

# Create sequences and labels
X_sequences, y_sequences = [], []

X = np.stack((data_duration, data_peak, data_counts, data_radial), axis=-1)
X = X.astype('float32')

# Use StandardScaler to scale your input data
scaler = StandardScaler()
X = scaler.fit_transform(X)

y = categories_encoded

print(X)

for i in range(len(X) - sequence_length):
    X_sequences.append(X[i:i + sequence_length])
    y_sequences.append(y[i + sequence_length])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

# Split the data into training and testing sets
train_size = int(0.8 * len(X_sequences))
X_train, X_test = X_sequences[:train_size], X_sequences[train_size:]
y_train, y_test = y_sequences[:train_size], y_sequences[train_size:]


# Create an LSTM and a GRU model in parallel
input_layer = Input(shape=(sequence_length, X_sequences.shape[2]))
lstm_layer = LSTM(50)(input_layer)
gru_layer = GRU(50, recurrent_dropout=0.6)(input_layer)

# Combine the LSTM and GRU outputs
combined = concatenate([lstm_layer, gru_layer], axis=-1)

output_layer = Dense(len(np.unique(categories_encoded)), activation='softmax')(combined)

model = Model(inputs=input_layer, outputs=output_layer)

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Implement learning rate scheduler
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Implement early stopping to prevent overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), callbacks=[lr_scheduler, early_stopping])

# Plot training history
plt.figure(figsize=(12, 6))

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.show()

# Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')



results.append([model_name, sequence_length, recurrent_dropout, epochs, batch_size, f'{test_accuracy * 100:.2f}%'])



results




# Assuming 'energy.keV' is a column with categorical data in the new data (2017-2018)
new_data_categories = new_solar_flare['energy.kev'].values

# Encode the categories for the new data using the same label encoder
new_categories_encoded = label_encoder.transform(new_data_categories)

# Assuming the other features in the new data have the same column names
new_data_duration = np.array(new_solar_flare['duration.s'])
new_data_peak = np.array(new_solar_flare['peak.c/s'])
new_data_counts = np.array(new_solar_flare['total.counts'])
new_data_radial = np.array(new_solar_flare['radial'])

# Create sequences and labels for the new data
new_X_sequences, new_y_sequences = [], []

new_X = np.stack((new_data_duration, new_data_peak, new_data_counts, new_data_radial), axis=-1)
new_X = new_X.astype('float32')

# Use the same StandardScaler to scale your input data
new_X = scaler.transform(new_X)

new_y = new_categories_encoded

for i in range(len(new_X) - sequence_length):
    new_X_sequences.append(new_X[i:i + sequence_length])
    new_y_sequences.append(new_y[i + sequence_length])

new_X_sequences = np.array(new_X_sequences)
new_y_sequences = np.array(new_y_sequences)

# Evaluate the model on the new data
new_test_loss, new_test_accuracy = model.evaluate(new_X_sequences, new_y_sequences)
print(f'New Test Accuracy: {new_test_accuracy * 100:.2f}%')




from sklearn.metrics import precision_score, recall_score, f1_score


# Evaluate the model on the new data
new_test_predictions = model.predict(new_X_sequences)
new_test_predictions_classes = np.argmax(new_test_predictions, axis=1)

precision = precision_score(new_y_sequences, new_test_predictions_classes, average='weighted')
recall = recall_score(new_y_sequences, new_test_predictions_classes, average='weighted')
f1 = f1_score(new_y_sequences, new_test_predictions_classes, average='weighted')

print(f'Precision: {precision * 100:.2f}%')
print(f'Recall: {recall * 100:.2f}%')
print(f'F1 Score: {f1 * 100:.2f}%')





# Extract data for the year 2016
year_to_extract = 2016
solar_flare_for_2016 =  solar_flare[solar_flare.index.year == year_to_extract]

solar_flare_for_2016



model_name="LSTM + GRU 2016 with recurrent_dropout"
epochs=10
batch_size=64
recurrent_dropout=0.9




import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Input
from tensorflow.keras.layers import concatenate
from tensorflow.keras.models import Model

# Assuming 'energy.keV' is a column with categorical data
categories = solar_flare_for_2016['energy.kev'].values

# Encode the categories
label_encoder = LabelEncoder()
categories_encoded = label_encoder.fit_transform(categories)

      
data_duration = np.array(solar_flare_for_2016['duration.s'])
data_peak = np.array(solar_flare_for_2016['peak.c/s'])
data_counts = np.array(solar_flare_for_2016['total.counts'])
data_radial = np.array(solar_flare_for_2016['radial'])

# Define the sequence length (number of previous categories to consider)
sequence_length = 5

# Create sequences and labels
X_sequences, y_sequences = [], []

X = np.stack((data_duration, data_peak, data_counts, data_radial), axis=-1)
X = X.astype('float32')

# Use StandardScaler to scale your input data
scaler = StandardScaler()
X = scaler.fit_transform(X)

y = categories_encoded

print(X)

for i in range(len(X) - sequence_length):
    X_sequences.append(X[i:i + sequence_length])
    y_sequences.append(y[i + sequence_length])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

# Split the data into training and testing sets
train_size = int(0.8 * len(X_sequences))
X_train, X_test = X_sequences[:train_size], X_sequences[train_size:]
y_train, y_test = y_sequences[:train_size], y_sequences[train_size:]


# Create an LSTM and a GRU model in parallel
input_layer = Input(shape=(sequence_length, X_sequences.shape[2]))
lstm_layer = LSTM(50)(input_layer)
gru_layer = GRU(50, recurrent_dropout=0.6)(input_layer)

# Combine the LSTM and GRU outputs
combined = concatenate([lstm_layer, gru_layer], axis=-1)

output_layer = Dense(len(np.unique(categories_encoded)), activation='softmax')(combined)

model = Model(inputs=input_layer, outputs=output_layer)

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Implement learning rate scheduler
lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Implement early stopping to prevent overfitting
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

# Train the model
history = model.fit(X_train, y_train, epochs=10, batch_size=64, validation_data=(X_test, y_test), callbacks=[lr_scheduler, early_stopping])

# Plot training history
plt.figure(figsize=(12, 6))

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.show()

# Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f'Test Accuracy: {test_accuracy * 100:.2f}%')





results.append([model_name, sequence_length, recurrent_dropout, epochs, batch_size, f'{test_accuracy * 100:.2f}%'])




# Assuming 'energy.keV' is a column with categorical data in the new data (2017-2018)
new_data_categories = new_solar_flare['energy.kev'].values

# Encode the categories for the new data using the same label encoder
new_categories_encoded = label_encoder.transform(new_data_categories)

# Assuming the other features in the new data have the same column names
new_data_duration = np.array(new_solar_flare['duration.s'])
new_data_peak = np.array(new_solar_flare['peak.c/s'])
new_data_counts = np.array(new_solar_flare['total.counts'])
new_data_radial = np.array(new_solar_flare['radial'])

# Create sequences and labels for the new data
new_X_sequences, new_y_sequences = [], []

new_X = np.stack((new_data_duration, new_data_peak, new_data_counts, new_data_radial), axis=-1)
new_X = new_X.astype('float32')

# Use the same StandardScaler to scale your input data
new_X = scaler.transform(new_X)

new_y = new_categories_encoded

for i in range(len(new_X) - sequence_length):
    new_X_sequences.append(new_X[i:i + sequence_length])
    new_y_sequences.append(new_y[i + sequence_length])

new_X_sequences = np.array(new_X_sequences)
new_y_sequences = np.array(new_y_sequences)

# Evaluate the model on the new data
new_test_loss, new_test_accuracy = model.evaluate(new_X_sequences, new_y_sequences)
print(f'New Test Accuracy: {new_test_accuracy * 100:.2f}%')




from sklearn.metrics import precision_score, recall_score, f1_score


# Evaluate the model on the new data
new_test_predictions = model.predict(new_X_sequences)
new_test_predictions_classes = np.argmax(new_test_predictions, axis=1)

precision = precision_score(new_y_sequences, new_test_predictions_classes, average='weighted')
recall = recall_score(new_y_sequences, new_test_predictions_classes, average='weighted')
f1 = f1_score(new_y_sequences, new_test_predictions_classes, average='weighted')

print(f'Precision: {precision * 100:.2f}%')
print(f'Recall: {recall * 100:.2f}%')
print(f'F1 Score: {f1 * 100:.2f}%')




results



import pandas as pd

headers=['Model Name', 'Sequence length', 'recurrent_dropout', 'epochs', 'batch_size', 'Accuracy%']

# Create DataFrame
df = pd.DataFrame(results, columns=headers)

# Display the DataFrame
df



print("hehe")