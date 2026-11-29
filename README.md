# camRecycle

A Streamlit app built at HackUTA 2023 that tells you whether a piece of waste is recyclable. You give it a photo and a Keras image classifier (`waste_model.h5`) labels it as recyclable or organic waste.

The sidebar has four pages:

- **Sample Data** runs the model on a bundled example image
- **Upload an Image** classifies a photo from your computer
- **Take a Photo** grabs a frame from your webcam with OpenCV and classifies it
- **Matching** captures a webcam photo

## Built with

- Streamlit for the interface
- TensorFlow / Keras for the classifier
- OpenCV and Pillow for images and the webcam

## Run it

The dependencies are pinned to 2021-era versions (TensorFlow 2.5), so use Python 3.8 or 3.9.

```
pip install -r requirements.txt
streamlit run final_app.py
```
