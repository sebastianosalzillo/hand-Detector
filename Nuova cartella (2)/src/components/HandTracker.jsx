import React, { useEffect, useRef, useState } from 'react';
import Webcam from 'react-webcam';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import clsx from 'clsx';

const HandTracker = () => {
    const webcamRef = useRef(null);
    const canvasRef = useRef(null);
    const [handLandmarker, setHandLandmarker] = useState(null);
    const [fingerCount, setFingerCount] = useState(null);
    const [gesture, setGesture] = useState(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        const createHandLandmarker = async () => {
            const vision = await FilesetResolver.forVisionTasks(
                "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
            );
            const landmarker = await HandLandmarker.createFromOptions(vision, {
                baseOptions: {
                    modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                    delegate: "GPU"
                },
                runningMode: "VIDEO",
                numHands: 2
            });
            setHandLandmarker(landmarker);
            setLoading(false);
        };
        createHandLandmarker();
    }, []);

    const detectHands = () => {
        if (webcamRef.current && webcamRef.current.video && handLandmarker) {
            const video = webcamRef.current.video;
            if (video.readyState !== 4) {
                requestAnimationFrame(detectHands);
                return;
            }

            try {
                const startTimeMs = performance.now();
                const results = handLandmarker.detectForVideo(video, startTimeMs);

                const canvas = canvasRef.current;
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);

                // Set canvas size to match video
                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;

                if (results.landmarks) {
                    let totalFingers = 0;
                    let detectedGesture = null;

                    for (const landmarks of results.landmarks) {
                        drawConnectors(ctx, landmarks);
                        drawLandmarks(ctx, landmarks);
                        const count = countFingers(landmarks);
                        totalFingers += count;

                        const gesture = detectGesture(landmarks, count);
                        if (gesture) detectedGesture = gesture;
                    }
                    setFingerCount(totalFingers);
                    setGesture(detectedGesture);
                } else {
                    setFingerCount(0);
                    setGesture(null);
                }
            } catch (error) {
                console.error("Error in detection loop:", error);
            }
        }
        requestAnimationFrame(detectHands);
    };

    useEffect(() => {
        if (handLandmarker && !loading) {
            detectHands();
        }
    }, [handLandmarker, loading]);

    const countFingers = (landmarks) => {
        // Thumb: 4, Index: 8, Middle: 12, Ring: 16, Pinky: 20
        // Joints: 
        // Thumb: 4 vs 3 (IP) or 2 (MCP)? Usually tip vs IP for thumb is tricky depending on hand side.
        // A simpler heuristic for thumb: check if tip.x is "outside" of ip.x relative to palm.
        // But for simplicity, let's use standard y-check for fingers and x-check for thumb.

        let count = 0;

        // Thumb
        // We need to know if it's left or right hand to know which way is "out".
        // MediaPipe gives handedness but let's try a geometric approach:
        // Compare thumb tip (4) x with mcp (2) x.
        // If x_4 < x_3 (for right hand palm facing camera) -> open?
        // Let's use a simpler heuristic: distance from wrist (0) to tip (4) vs wrist to ip (3).
        // If tip is further from wrist than ip, it's extended.
        // Actually, checking if tip is to the side of the knuckles is better.
        // Let's assume palm facing camera.
        // Thumb tip (4) vs IP (3).
        // If we just check if 4 is higher than 3? No, thumb moves sideways.

        // Let's stick to the standard:
        // Fingers 2-5: tip.y < pip.y (assuming up is -y)
        const tips = [8, 12, 16, 20];
        const pips = [6, 10, 14, 18]; // PIP joints

        // Check fingers (Index to Pinky)
        for (let i = 0; i < 4; i++) {
            if (landmarks[tips[i]].y < landmarks[pips[i]].y) {
                count++;
            }
        }

        // Thumb (Check x distance or simple distance from pinky base)
        // A robust way: check if thumb tip is farther from pinky mcp (17) than thumb ip (3) is.
        // Or just check if tip.x is outside the hand bounding box defined by other fingers?
        // Let's try: if thumb tip (4) x is < thumb ip (3) x (for right hand) or > (for left).
        // But we don't know hand side easily without checking handedness array which is separate.
        // Let's use the "tip is higher than MCP" if hand is vertical? No.
        // Let's use: Distance from wrist(0) to tip(4) > Distance from wrist(0) to IP(3) * 1.1
        // This works regardless of orientation usually.

        const wrist = landmarks[0];
        const thumbTip = landmarks[4];
        const thumbIp = landmarks[3];

        const distTip = Math.hypot(thumbTip.x - wrist.x, thumbTip.y - wrist.y);
        const distIp = Math.hypot(thumbIp.x - wrist.x, thumbIp.y - wrist.y);

        if (distTip > distIp * 1.1) { // 1.1 threshold to avoid jitter
            count++;
        }

        return count;
    };

    const detectGesture = (landmarks, fingerCount) => {
        const thumbTip = landmarks[4];
        const indexTip = landmarks[8];
        const distanceThumbIndex = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y);

        // OK Gesture: Thumb and Index touching (close distance), others extended
        // We need to check if others are extended. 
        // We know total finger count. 
        // If OK, thumb and index are "closed" (or forming a circle), so they might not be counted as "extended" by the simple y-check depending on orientation,
        // OR they are just touching.
        // Let's rely on specific finger states.

        const isThumbIndexTouching = distanceThumbIndex < 0.05; // Threshold for touching

        // Check if Middle, Ring, Pinky are extended
        const tips = [12, 16, 20];
        const pips = [10, 14, 18];
        let otherFingersExtended = true;
        for (let i = 0; i < 3; i++) {
            if (landmarks[tips[i]].y >= landmarks[pips[i]].y) {
                otherFingersExtended = false;
                break;
            }
        }

        if (isThumbIndexTouching && otherFingersExtended) {
            return "OK 👌";
        }

        // Hello/Wave: All fingers extended (Count 5)
        if (fingerCount === 5) {
            return "Hello 👋";
        }

        return null;
    };

    const drawConnectors = (ctx, landmarks) => {
        ctx.strokeStyle = '#00FF00';
        ctx.lineWidth = 2;

        const connections = [
            [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
            [0, 5], [5, 6], [6, 7], [7, 8], // Index
            [0, 9], [9, 10], [10, 11], [11, 12], // Middle
            [0, 13], [13, 14], [14, 15], [15, 16], // Ring
            [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
            [5, 9], [9, 13], [13, 17] // Palm
        ];

        connections.forEach(([start, end]) => {
            const p1 = landmarks[start];
            const p2 = landmarks[end];
            ctx.beginPath();
            ctx.moveTo(p1.x * ctx.canvas.width, p1.y * ctx.canvas.height);
            ctx.lineTo(p2.x * ctx.canvas.width, p2.y * ctx.canvas.height);
            ctx.stroke();
        });
    };

    const drawLandmarks = (ctx, landmarks) => {
        ctx.fillStyle = '#FF0000';
        landmarks.forEach(point => {
            ctx.beginPath();
            ctx.arc(point.x * ctx.canvas.width, point.y * ctx.canvas.height, 4, 0, 2 * Math.PI);
            ctx.fill();
        });
    };

    return (
        <div className="app-container">
            {loading && (
                <div className="loading-overlay">
                    Loading AI Model...
                </div>
            )}

            <div className="video-wrapper">
                <Webcam
                    ref={webcamRef}
                    className="video-element"
                    mirrored={true}
                />
                <canvas
                    ref={canvasRef}
                    className="canvas-element"
                    style={{ transform: 'scaleX(-1)' }} // Mirror canvas to match mirrored webcam
                />

                <div className="counter-card">
                    <h2 className="counter-label">Fingers Detected</h2>
                    <div className="counter-value">
                        {fingerCount !== null ? fingerCount : '-'}
                    </div>
                    {gesture && (
                        <div className="gesture-display">
                            {gesture}
                        </div>
                    )}
                </div>
            </div>

            <div className="instruction-text">
                Show your hand to the camera
            </div>
        </div>
    );
};

export default HandTracker;
