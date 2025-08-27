using Emgu.CV;
using Emgu.CV.Structure;
using Microsoft.AspNetCore.Mvc;
using System.Drawing;
using System.Drawing.Imaging; // Added for ImageFormat
using System.IO;
using Emgu.CV.Face; // Add this namespace for LBPHFaceRecognizer
using Emgu.CV.Util; // Add this namespace for VectorOfMat

public class FaceTrainer
{
    private LBPHFaceRecognizer _recognizer;
    private CascadeClassifier _faceCascade;

    public FaceTrainer()
    {
        _recognizer = new LBPHFaceRecognizer(1, 8, 8, 8, 100);
        _faceCascade = new CascadeClassifier("haarcascade_frontalface_default.xml");
    }

    // Train with known image
    public void Train(string imagePath, int label)
    {
        var image = new Image<Gray, byte>(imagePath);
        var faces = _faceCascade.DetectMultiScale(image, 1.1, 10);

        if (faces.Length > 0)
        {
            var faceImg = image.Copy(faces[0]).Resize(100, 100, Emgu.CV.CvEnum.Inter.Linear);

            using (var images = new VectorOfMat(faceImg.Mat))
            using (var labels = new VectorOfInt(new int[] { label }))
            {
                _recognizer.Train(images, labels);
            }
        }
    }

    // Predict from live frame
    public (bool, Rectangle) Predict(Image<Bgr, byte> frame)
    {
        var gray = frame.Convert<Gray, byte>();
        var faces = _faceCascade.DetectMultiScale(gray, 1.1, 10);

        foreach (var face in faces)
        {
            var faceImg = gray.Copy(face).Resize(100, 100, Emgu.CV.CvEnum.Inter.Linear);
            var result = _recognizer.Predict(faceImg);

            if (result.Label == 1 && result.Distance < 60) // label=1 means Target
            {
                return (true, face);
            }
            else
            {
                return (false, face);
            }
        }

        return (false, Rectangle.Empty);
    }
}
