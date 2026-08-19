import mediapipe as mp
print("--- DIAGNOSTIC TEST ---")
print("MediaPipe is loading from this exact location:")
print(mp.__file__)
print("-----------------------")

try:
    print(mp.solutions)
    print("SUCCESS! MediaPipe 'solutions' is found and working.")
except AttributeError:
    print("FAILED! The 'solutions' attribute is missing.")