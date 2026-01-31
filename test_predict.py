from predict import load_model, predict, visualize_prediction

model = load_model("final_classifier.pth")  


predict("images/6.jpg", model)
visualize_prediction("images/6.jpg", model)

