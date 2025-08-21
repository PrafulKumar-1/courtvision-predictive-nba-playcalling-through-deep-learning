import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Generate synthetic NBA play data
np.random.seed(42)
n_samples = 1000

data = {
    'player1_score': np.random.randint(0, 30, n_samples),
    'player2_score': np.random.randint(0, 30, n_samples),
    'player3_score': np.random.randint(0, 30, n_samples),
    'player4_score': np.random.randint(0, 30, n_samples),
    'player5_score': np.random.randint(0, 30, n_samples),
    'time_remaining': np.random.randint(1, 600, n_samples), #seconds
    'opponent_defensive_strength': np.random.rand(n_samples),
    'play_type': np.random.choice(['Isolation', 'PickAndRoll', 'PostUp', 'Transition', 'SpotUp'], n_samples),
    'score_probability': np.random.rand(n_samples) # Target variable: probability of scoring
}

df = pd.DataFrame(data)

# Convert play_type to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['play_type'])

# Prepare data for the model
X = df.drop('score_probability', axis=1)
y = df['score_probability']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build the deep learning model
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid')) # Output is a probability

# Compile the model
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Train the model
model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

# Evaluate the model
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f'Mean Absolute Error: {mae}')

# Make predictions (example)
sample_input = X_test[0].reshape(1, -1)
prediction = model.predict(sample_input)[0][0]
print(f'Predicted score probability for sample input: {prediction}')

# Example of recommending a play based on prediction (simplified)
def recommend_play(player_scores, time_remaining, opponent_defense, play_type):
    input_data = {
        'player1_score': [player_scores[0]],
        'player2_score': [player_scores[1]],
        'player3_score': [player_scores[2]],
        'player4_score': [player_scores[3]],
        'player5_score': [player_scores[4]],
        'time_remaining': [time_remaining],
        'opponent_defensive_strength': [opponent_defense],
        'play_type_Isolation': [1 if play_type == 'Isolation' else 0],
        'play_type_PickAndRoll': [1 if play_type == 'PickAndRoll' else 0],
        'play_type_PostUp': [1 if play_type == 'PostUp' else 0],
        'play_type_Transition': [1 if play_type == 'Transition' else 0],
        'play_type_SpotUp': [1 if play_type == 'SpotUp' else 0]
    }
    input_df = pd.DataFrame(input_data)
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0][0]
    return prediction

player_scores = [20, 15, 10, 5, 2]
time_remaining = 120
opponent_defense = 0.7

plays = ['Isolation', 'PickAndRoll', 'PostUp', 'Transition', 'SpotUp']
play_predictions = {}
for play in plays:
    play_predictions[play] = recommend_play(player_scores, time_remaining, opponent_defense, play)

best_play = max(play_predictions, key=play_predictions.get)
print(f"Recommended play: {best_play} with predicted score probability: {play_predictions[best_play]}")