"use client";

import { Camera, CameraOff, Sun, Moon } from "lucide-react";
import { useState, useEffect, useRef } from "react";
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection';
import '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgl';

export default function App() {
  const [isDark, setIsDark] = useState(false);
  const [isCameraOn, setIsCameraOn] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [facesDetected, setFacesDetected] = useState(0);
  const [modelLoading, setModelLoading] = useState(false);
  
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const detectorRef = useRef<faceLandmarksDetection.FaceLandmarksDetector | null>(null);
  const animationRef = useRef<number | null>(null);

  useEffect(() => {
    if (isDark) {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
  }, [isDark]);

  // Initialize Face Detector
  useEffect(() => {
    const loadModel = async () => {
      setModelLoading(true);
      try {
        const model = faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh;
        const detectorConfig = {
          runtime: 'tfjs' as const,
          maxFaces: 5,
          refineLandmarks: true
        };
        const detector = await faceLandmarksDetection.createDetector(model, detectorConfig);
        detectorRef.current = detector;
        setModelLoading(false);
      } catch (err) {
        console.error("Failed to load model:", err);
        setModelLoading(false);
      }
    };

    loadModel();

    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, []);

  const drawFaceMesh = (faces: any[], ctx: CanvasRenderingContext2D) => {
    faces.forEach((face) => {
      const keypoints = face.keypoints;
      
      // Draw face mesh points
      ctx.fillStyle = '#3B82F6';
      keypoints.forEach((keypoint: any) => {
        ctx.beginPath();
        ctx.arc(keypoint.x, keypoint.y, 1, 0, 2 * Math.PI);
        ctx.fill();
      });

      // Draw connections for specific features
      const drawPath = (indices: number[], color: string, lineWidth: number) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.beginPath();
        indices.forEach((idx, i) => {
          const point = keypoints[idx];
          if (i === 0) {
            ctx.moveTo(point.x, point.y);
          } else {
            ctx.lineTo(point.x, point.y);
          }
        });
        ctx.stroke();
      };

      // Face outline
      const faceOval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10];
      drawPath(faceOval, '#60A5FA', 2);

      // Left eye
      const leftEye = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7];
      drawPath(leftEye, '#60A5FA', 1.5);

      // Right eye
      const rightEye = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249];
      drawPath(rightEye, '#60A5FA', 1.5);

      // Lips outer
      const lipsOuter = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61];
      drawPath(lipsOuter, '#60A5FA', 1.5);
    });
  };

  const detectFaces = async () => {
    if (videoRef.current && detectorRef.current && videoRef.current.readyState === 4) {
      const faces = await detectorRef.current.estimateFaces(videoRef.current);
      
      if (canvasRef.current) {
        const canvas = canvasRef.current;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          canvas.width = videoRef.current.videoWidth;
          canvas.height = videoRef.current.videoHeight;
          
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          
          if (faces.length > 0) {
            setFacesDetected(faces.length);
            drawFaceMesh(faces, ctx);
          } else {
            setFacesDetected(0);
          }
        }
      }
    }
    
    if (isCameraOn) {
      animationRef.current = requestAnimationFrame(detectFaces);
    }
  };

  const startCamera = async () => {
    if (!detectorRef.current) {
      setError("Face detection model is still loading. Please wait...");
      return;
    }

    setIsLoading(true);
    setError("");
    
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          width: 1280, 
          height: 720,
          facingMode: "user"
        }
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current?.play();
          detectFaces();
        };
      }
      
      streamRef.current = stream;
      setIsCameraOn(true);
      setIsLoading(false);
    } catch (err) {
      setError("Failed to access camera. Please ensure camera permissions are granted.");
      setIsLoading(false);
      console.error("Camera error:", err);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    if (animationRef.current) {
      cancelAnimationFrame(animationRef.current);
      animationRef.current = null;
    }

    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      if (ctx) {
        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      }
    }
    
    setIsCameraOn(false);
    setFacesDetected(0);
  };

  const toggleCamera = () => {
    if (isCameraOn) {
      stopCamera();
    } else {
      startCamera();
    }
  };

  const toggleTheme = () => {
    setIsDark(!isDark);
  };

  return (
    <div className="min-h-screen bg-background text-foreground flex items-center justify-center p-4">
      <div className="w-full max-w-5xl">
        
        {/* Top Controls - Camera and Theme Toggle */}
        <div className="flex justify-between mb-8">
          <button
            onClick={toggleCamera}
            disabled={isLoading || modelLoading}
            className="p-2 border-2 border-foreground bg-background hover:bg-foreground hover:text-background transition-colors duration-200 disabled:opacity-50"
            aria-label={isCameraOn ? "Turn off camera" : "Turn on camera"}
          >
            {isCameraOn ? <CameraOff className="w-5 h-5" /> : <Camera className="w-5 h-5" />}
          </button>

          <button
            onClick={toggleTheme}
            className="p-2 border-2 border-foreground bg-background hover:bg-foreground hover:text-background transition-colors duration-200"
            aria-label="Toggle theme"
          >
            {isDark ? <Sun className="w-5 h-5" /> : <Moon className="w-5 h-5" />}
          </button>
        </div>

        {/* Header */}
        <div className="text-center mb-12">
          <div className="flex items-center justify-center gap-3 mb-4">
            <Camera className="w-12 h-12" />
          </div>
          <h1 className="text-5xl md:text-6xl lg:text-7xl tracking-tight mb-3">
            Face Detection
          </h1>
          <p className="text-xl md:text-2xl text-muted-foreground">
            Real-time Face Mesh Tracking
          </p>
        </div>

        {/* Main Card */}
        <div className="bg-background border-4 border-foreground p-8">
          <div className="w-16 h-1 bg-blue-600 mb-8"></div>
          
          {/* Model Loading State */}
          {modelLoading && (
            <div className="mb-6 p-4 border-2 border-blue-600 bg-blue-50 dark:bg-blue-950 text-blue-600">
              Loading face detection model...
            </div>
          )}
          
          {/* Camera Output Window */}
          <div className="relative bg-black border-2 border-foreground aspect-video flex items-center justify-center overflow-hidden">
            {!isCameraOn && !isLoading && (
              <div className="text-center text-white p-8">
                <Camera className="w-16 h-16 mx-auto mb-4 opacity-50" />
                <p className="text-lg">Click the camera button to start</p>
              </div>
            )}
            
            {isLoading && (
              <div className="text-center text-white p-8">
                <p className="text-lg">Loading camera...</p>
              </div>
            )}

            <video
              ref={videoRef}
              className={`absolute inset-0 w-full h-full object-cover ${!isCameraOn ? 'hidden' : ''}`}
              playsInline
            />
            
            <canvas
              ref={canvasRef}
              className={`absolute inset-0 w-full h-full ${!isCameraOn ? 'hidden' : ''}`}
            />
          </div>

          {/* Status Information */}
          {isCameraOn && (
            <div className="mt-6 p-4 border-2 border-foreground bg-background">
              <div className="flex justify-between items-center">
                <span className="text-muted-foreground">Faces Detected:</span>
                <span className="text-2xl text-blue-600">{facesDetected}</span>
              </div>
            </div>
          )}

          {/* Error State */}
          {error && (
            <div className="mt-6 p-4 border-2 border-red-600 bg-red-50 dark:bg-red-950 text-red-600">
              {error}
            </div>
          )}
        </div>

        {/* Footer Info */}
        <div className="mt-8 text-center text-sm text-muted-foreground">
          <p>Uses TensorFlow.js Face Mesh for real-time facial landmark detection</p>
        </div>

      </div>
    </div>
  );
}

