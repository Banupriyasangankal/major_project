
import React, { useEffect, useRef, useState } from 'react';
import {
  ShieldCheck, LayoutDashboard, Image, Video, Camera,
  History, Upload, Play, Square, AlertTriangle, Car,
  Construction, Route, Activity, Wifi, WifiOff, RefreshCw
} from 'lucide-react';

const API = import.meta.env.VITE_API_URL || '';
const WS = import.meta.env.VITE_WS_URL || `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}/ws/live`;

export default function App() {
  const [page, setPage] = useState('Dashboard');
  const [summary, setSummary] = useState({
    sessions: 0,
    detections: 0,
    by_type: {}
  });
  const [history, setHistory] = useState([]);
  const [alerts, setAlerts] = useState([]);
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [live, setLive] = useState(false);
  const [liveResult, setLiveResult] = useState(null);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState('');
  const [cameraSource, setCameraSource] = useState('pc');
  const [phoneUrl, setPhoneUrl] = useState('http://100.89.108.70:8080');

  const videoRef = useRef(null);
  const phoneRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const socketRef = useRef(null);
  const timerRef = useRef(null);
  const fileRef = useRef(null);

  // Load dashboard statistics and history
  const refresh = async () => {
    try {
      const [s, h, a] = await Promise.all([
        fetch(API + '/api/dashboard/summary'),
        fetch(API + '/api/sessions'),
        fetch(API + '/api/alerts')
      ]);

      if (s.ok) setSummary(await s.json());
      if (h.ok) setHistory(await h.json());
      if (a.ok) setAlerts(await a.json());
    } catch (e) {
      console.error('Dashboard refresh failed:', e);
    }
  };

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 10000);
    return () => clearInterval(timer);
  }, []);

  // Image and video analysis
  const analyze = async (type) => {
    if (!file) return;

    setBusy(true);
    setError('');
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(
        API + (type === 'image'
          ? '/api/detect/image'
          : '/api/detect/video'),
        {
          method: 'POST',
          body: formData
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Analysis failed');
      }

      setResult(data);
      refresh();
    } catch (e) {
      setError(e.message + ' — Check that the backend is running.');
    } finally {
      setBusy(false);
    }
  };

  // Stop live camera
  const stopLive = () => {
    clearTimeout(timerRef.current);
    timerRef.current = null;

    if (socketRef.current) {
      socketRef.current.close();
      socketRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }

    if (phoneRef.current) {
      phoneRef.current.src = '';
    }

    setLive(false);
    setConnected(false);
    setLiveResult(null);
  };

  // Start PC or Android phone camera and send frames to backend
  const startLive = async () => {
    setError('');
    setLiveResult(null);

    try {
      let sourceElement;

      if (cameraSource === 'pc') {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' } },
          audio: false
        });

        streamRef.current = stream;

        if (!videoRef.current) {
          throw new Error('Camera video element is unavailable');
        }

        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        sourceElement = videoRef.current;
      } else {
        if (!phoneRef.current) {
          throw new Error('Phone camera element is unavailable');
        }

        const baseUrl = phoneUrl.trim().replace(/\/+$/, '');

        if (!baseUrl.startsWith('http://') && !baseUrl.startsWith('https://')) {
          throw new Error('Enter a valid phone camera address');
        }

        const phoneImage = phoneRef.current;
        phoneImage.crossOrigin = 'anonymous';

        await new Promise((resolve, reject) => {
          phoneImage.onload = resolve;
          phoneImage.onerror = () => reject(
            new Error('Could not load phone stream. Check its address and server.')
          );
          phoneImage.src = baseUrl + '/video';

          if (phoneImage.complete && phoneImage.naturalWidth > 0) {
            resolve();
          }
        });

        sourceElement = phoneImage;
      }

      const ws = new WebSocket(WS);
      socketRef.current = ws;

      const scheduleNextFrame = () => {
        clearTimeout(timerRef.current);
        timerRef.current = setTimeout(sendFrame, 100);
      };

      const sendFrame = () => {
        if (!sourceElement || !canvasRef.current ||
            ws.readyState !== WebSocket.OPEN) {
          return;
        }

        const width = cameraSource === 'pc'
          ? sourceElement.videoWidth
          : sourceElement.naturalWidth;

        const height = cameraSource === 'pc'
          ? sourceElement.videoHeight
          : sourceElement.naturalHeight;

        if (!width || !height) {
          scheduleNextFrame();
          return;
        }

        if (ws.bufferedAmount > 0) {
          scheduleNextFrame();
          return;
        }

        const canvas = canvasRef.current;
        canvas.width = 640;
        canvas.height = Math.round(640 * height / width);

        const context = canvas.getContext('2d');
        context.drawImage(sourceElement, 0, 0, canvas.width, canvas.height);

        canvas.toBlob(blob => {
          if (blob && ws.readyState === WebSocket.OPEN) {
            ws.send(blob);
          } else if (ws.readyState === WebSocket.OPEN) {
            scheduleNextFrame();
          }
        }, 'image/jpeg', 0.72);
      };

      ws.onopen = () => {
        setConnected(true);
        setLive(true);
        sendFrame();
      };

      ws.onmessage = event => {
        try {
          setLiveResult(JSON.parse(event.data));
        } catch (e) {
          console.error('Invalid live response:', e);
        }
        scheduleNextFrame();
      };

      ws.onerror = () => {
        setError('Live connection failed. Check that the backend is running.');
      };

      ws.onclose = () => {
        clearTimeout(timerRef.current);
        timerRef.current = null;
        setConnected(false);
        setLive(false);
      };

    } catch (e) {
      stopLive();
      setError(
        'Camera could not start: ' + e.message +
        '. For phone camera, check the phone address and browser access.'
      );
    }
  };

  // Clean up camera and WebSocket when the component closes
  useEffect(() => {
    return () => {
      clearTimeout(timerRef.current);

      if (socketRef.current) socketRef.current.close();

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
      }
    };
  }, []);

  const nav = [
    ['Dashboard', LayoutDashboard],
    ['Image Detection', Image],
    ['Video Detection', Video],
    ['Live Camera', Camera],
    ['History', History]
  ];

  const count = (type) => summary.by_type?.[type] || 0;

  const obstacleCount =
    count('dynamic_obstacle') + count('static_obstacle');

  return (
    <div className="shell">

      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brandIcon">
            <ShieldCheck />
          </div>
          <div>
            <b>RoadGuard</b>
            <small>ROAD SAFETY</small>
          </div>
        </div>

        <div className="navLabel">WORKSPACE</div>

        {nav.map(([name, Icon]) => (
          <button
            key={name}
            onClick={() => {
              setPage(name);
              setError('');
            }}
            className={'navItem ' + (page === name ? 'active' : '')}
          >
            <Icon size={18} />
            {name}
          </button>
        ))}

        <div className="sideBottom">
          <div className="statusDot" />
          Prototype environment
          <small>Detection models connected</small>
        </div>
      </aside>

      {/* MAIN CONTENT */}
      <main className="main">

        <header className="topbar">
          <div>
            <div className="eyebrow">ROAD SAFETY MONITORING</div>
            <h1>{page}</h1>
          </div>

          <div className="topRight">
            <span className="statusPill">
              <span className="greenDot" />
              API workspace
            </span>

            <button className="iconBtn" onClick={refresh} title="Refresh">
              <RefreshCw size={17} />
            </button>
          </div>
        </header>

        {error && (
          <div className="error">
            <AlertTriangle size={18} />
            {error}
          </div>
        )}

        {/* DASHBOARD */}
        {page === 'Dashboard' && (
          <>
            <section className="welcome">
              <div>
                <span className="tag">ROAD ANALYSIS</span>

                <h2>
                  See the road.
                  <br />
                  <em>Spot the risk.</em>
                </h2>

                <p>
                  Analyze road images, recorded videos, or a mobile
                  live camera feed from one workspace.
                </p>

                <button
                  className="primary"
                  onClick={() => setPage('Live Camera')}
                >
                  <Camera size={17} />
                  Open live camera
                </button>
              </div>

              <div className="heroGraphic">
                <div className="roadLines" />
                <Route size={94} />
                <span className="scan scan1" />
                <span className="scan scan2" />
              </div>
            </section>

            <section className="stats">
              <Stat
                icon={Activity}
                label="Detection sessions"
                value={summary.sessions}
              />

              <Stat
                icon={AlertTriangle}
                label="Recorded detections"
                value={summary.detections}
              />

              <Stat
                icon={Car}
                label="Obstacles"
                value={obstacleCount}
              />

              <Stat
                icon={Construction}
                label="Potholes"
                value={count('pothole')}
              />
            </section>

            <div className="sectionHead">
              <div>
                <h3>Recent Safety Alerts</h3>
                <p>Obstacle, pothole and experimental lane-drift alerts recorded during live detection.</p>
              </div>
            </div>

            <div style={{ display: 'grid', gap: '10px', marginBottom: '24px' }}>
              {alerts.length === 0 ? (
                <p>No safety alerts recorded yet.</p>
              ) : (
                alerts.slice(0, 5).map(alert => (
                  <div
                    key={alert.id}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '12px',
                      padding: '14px',
                      border: '1px solid #f0c78a',
                      borderRadius: '10px',
                      background: '#fff8ed'
                    }}
                  >
                    <AlertTriangle size={20} color="#c77716" />
                    <div>
                      <strong>{alert.message}</strong>
                      <div style={{ fontSize: '12px', marginTop: '4px', color: '#765d42' }}>
                        Session #{alert.session_id} · {new Date(alert.created_at).toLocaleString()}
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>

            <div className="sectionHead">
              <div>
                <h3>Choose an input source</h3>
                <p>Start with an image, video, or live camera.</p>
              </div>
            </div>

            <div className="actionGrid">
              <Action
                icon={Image}
                title="Image detection"
                desc="Upload a road image for analysis."
                onClick={() => setPage('Image Detection')}
              />

              <Action
                icon={Video}
                title="Video detection"
                desc="Analyze frames from a recorded clip."
                onClick={() => setPage('Video Detection')}
              />

              <Action
                icon={Camera}
                title="Mobile live camera"
                desc="Use your phone as a continuous camera."
                onClick={() => setPage('Live Camera')}
              />
            </div>
          </>
        )}

        {/* IMAGE AND VIDEO UPLOAD */}
        {(page === 'Image Detection' || page === 'Video Detection') && (
          <>
            <div className="panel">
              <div className="panelTitle">
                <div>
                  <h3>
                    {page === 'Image Detection'
                      ? 'Upload a road image'
                      : 'Upload a road video'}
                  </h3>

                  <p>
                    {page === 'Image Detection'
                      ? 'Supported image formats: JPG, PNG, JPEG'
                      : 'Select a recorded road video for analysis'}
                  </p>
                </div>

                <span className="tag">UPLOAD</span>
              </div>

              <div
                className="dropzone"
                onClick={() => fileRef.current?.click()}
              >
                <input
                  ref={fileRef}
                  hidden
                  type="file"
                  accept={
                    page === 'Image Detection'
                      ? 'image/*'
                      : 'video/*'
                  }
                  onChange={e => {
                    setFile(e.target.files[0] || null);
                    setResult(null);
                  }}
                />

                <div className="uploadIcon">
                  <Upload />
                </div>

                <b>
                  {file
                    ? file.name
                    : 'Choose a file or drag it here'}
                </b>

                <span>Click to browse your device</span>
              </div>

              {file && (
                <div className="fileRow">
                  <span>{file.name}</span>

                  <button
                    className="textBtn"
                    onClick={() => {
                      setFile(null);
                      setResult(null);
                      if (fileRef.current) fileRef.current.value = '';
                    }}
                  >
                    Remove
                  </button>
                </div>
              )}

              <button
                className="primary"
                disabled={!file || busy}
                onClick={() =>
                  analyze(
                    page === 'Image Detection' ? 'image' : 'video'
                  )
                }
              >
                {busy
                  ? 'Analyzing…'
                  : (
                    <>
                      <Activity size={17} />
                      Analyze {page === 'Image Detection' ? 'image' : 'video'}
                    </>
                  )}
              </button>
            </div>

            {result && <Result data={result} />}
          </>
        )}

        {/* LIVE CAMERA */}
        {page === 'Live Camera' && (
          <div className="liveLayout">

            <div className="panel livePanel">
              <div className="panelTitle">
                <div>
                  <h3>Live road camera</h3>
                  <p>
                    Use the rear camera of your mobile phone when available.
                  </p>
                </div>

                <span className={'liveBadge ' + (connected ? 'on' : '')}>
                  {connected ? <Wifi size={14} /> : <WifiOff size={14} />}
                  {connected ? 'CONNECTED' : 'OFFLINE'}
                </span>
              </div>

              <div className="liveControls" style={{ marginBottom: '12px' }}>
                <label>
                  Camera source:
                  <select
                    value={cameraSource}
                    onChange={(e) => setCameraSource(e.target.value)}
                    disabled={live}
                    style={{ marginLeft: '10px', padding: '8px' }}
                  >
                    <option value="pc">PC Webcam</option>
                    <option value="phone">Phone Webcam</option>
                  </select>
                </label>
              </div>

              {cameraSource === 'phone' && (
                <div style={{ marginBottom: '12px' }}>
                  <label>
                    Phone camera address:
                    <input
                      type="text"
                      value={phoneUrl}
                      onChange={(e) => setPhoneUrl(e.target.value)}
                      disabled={live}
                      placeholder="http://100.89.108.70:8080"
                      style={{ width: '100%', padding: '9px', marginTop: '6px' }}
                    />
                  </label>
                </div>
              )}

              <div className="videoBox">

                {/* Keep video mounted so cameraRef is available */}
                <img
                  ref={phoneRef}
                  alt=""
                  style={{
                    position: 'absolute',
                    width: '1px',
                    height: '1px',
                    opacity: 0,
                    pointerEvents: 'none'
                  }}
                />

                <video
                  ref={videoRef}
                  muted
                  playsInline
                  autoPlay
                  style={{
                    position: 'absolute',
                    width: '1px',
                    height: '1px',
                    opacity: 0,
                    pointerEvents: 'none'
                  }}
                />

                {liveResult?.annotated_image ? (
                  <img
                    src={
                      'data:image/jpeg;base64,' +
                      liveResult.annotated_image
                    }
                    alt="Live annotated road detection"
                    style={{
                      width: '100%',
                      height: '100%',
                      objectFit: 'contain'
                    }}
                  />
                ) : (
                  <div className="cameraPlaceholder">
                    <Camera size={42} />
                    <b>Camera preview</b>
                    <span>
                      Choose PC Webcam or Phone Webcam, then press Start
                    </span>
                  </div>
                )}

                <canvas ref={canvasRef} hidden />
              </div>

              <div className="liveControls">
                <button
                  className="primary"
                  disabled={live}
                  onClick={startLive}
                >
                  <Play size={16} />
                  Start live camera
                </button>

                <button
                  className="secondary"
                  disabled={!live}
                  onClick={stopLive}
                >
                  <Square size={15} />
                  Stop
                </button>
              </div>
            </div>

            <div className="panel liveInfo">
              <h3>Live detections</h3>
              <p>Latest response from the detection service.</p>

              {liveResult ? (
                <>
                  <div className="miniStat">
                    <b>{liveResult.detections?.length || 0}</b>
                    <span>Detections in latest frame</span>
                  </div>

                  <div className="resultList">
                    {(liveResult.detections || []).map((d, i) => (
                      <div className="resultItem" key={i}>
                        <b>{d.type}</b>
                        <span>{d.label}</span>
                        <small>
                          {d.confidence != null
                            ? Math.round(d.confidence * 100) + '%'
                            : '—'}
                        </small>
                      </div>
                    ))}
                  </div>

                  <small className="muted">
                    {liveResult.meta?.message}
                  </small>
                </>
              ) : (
                <div className="empty">
                  Waiting for camera frames…
                </div>
              )}
            </div>
          </div>
        )}

        {/* HISTORY */}
        {page === 'History' && (
          <div className="panel">
            <div className="panelTitle">
              <div>
                <h3>Recent detection sessions</h3>
                <p>Saved image, video, and live-camera sessions.</p>
              </div>

              <button
                className="secondary small"
                onClick={refresh}
              >
                <RefreshCw size={14} />
                Refresh
              </button>
            </div>

            {history.length ? (
              <div className="tableWrap">
                <table>
                  <thead>
                    <tr>
                      <th>Session</th>
                      <th>Input</th>
                      <th>Source</th>
                      <th>Detections</th>
                      <th>Status</th>
                    </tr>
                  </thead>

                  <tbody>
                    {history.map(item => (
                      <tr key={item.id}>
                        <td>#{item.id}</td>
                        <td>{item.input_type}</td>
                        <td>{item.source_name || 'Live stream'}</td>
                        <td>{item.detection_count}</td>
                        <td>
                          <span className="tag">{item.status}</span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty">
                No sessions saved yet. Run an image or video analysis to get started.
              </div>
            )}
          </div>
        )}

        <footer>
          RoadGuard · Academic prototype · Detection results are advisory only
        </footer>
      </main>
    </div>
  );
}


// DASHBOARD STATISTIC
function Stat({ icon: Icon, label, value }) {
  return (
    <div className="stat">
      <div className="statIcon">
        <Icon size={19} />
      </div>
      <div>
        <strong>{value}</strong>
        <span>{label}</span>
      </div>
    </div>
  );
}


// DASHBOARD ACTION CARD
function Action({ icon: Icon, title, desc, onClick }) {
  return (
    <button className="actionCard" onClick={onClick}>
      <div className="actionIcon">
        <Icon />
      </div>
      <b>{title}</b>
      <span>{desc}</span>
      <small>Open workspace →</small>
    </button>
  );
}


// IMAGE OR VIDEO ANALYSIS RESULT
function Result({ data }) {
  const isImage = data.input_type === 'image';
  const isVideo = data.input_type === 'video';

  return (
    <div className="panel resultPanel">
      <h3>Analysis result · Session #{data.session_id}</h3>

      <p>{data.meta?.message || data.meta?.note}</p>

      <div className="miniStat">
        <b>{data.detections?.length || 0}</b>
        <span>Detections returned</span>
      </div>

      {/* Display actual annotated image */}
      {isImage && data.annotated_image && (
        <div style={{ marginTop: '20px' }}>
          <h3>Annotated road image</h3>

          <img
            src={'data:image/jpeg;base64,' + data.annotated_image}
            alt="Road image with detected objects and lane markings"
            style={{
              display: 'block',
              width: '100%',
              maxHeight: '650px',
              objectFit: 'contain',
              background: '#080f1c',
              borderRadius: '12px',
              marginTop: '12px'
            }}
          />

          <p className="hint">
            Green markings show detected lanes. Bounding boxes show detected
            objects and potholes.
          </p>
        </div>
      )}

      {/* Display annotated video */}
      {isVideo && data.annotated_video_url && (
        <div style={{ marginTop: '20px' }}>
          <h3>Processed Road Safety Video</h3>

          <video
            key={data.annotated_video_url}
            src={data.annotated_video_url}
            controls
            playsInline
            preload="metadata"
            style={{
              display: 'block',
              width: '100%',
              maxHeight: '650px',
              background: '#080f1c',
              borderRadius: '12px',
              marginTop: '12px'
            }}
          >
            Your browser does not support HTML video playback.
          </video>

          <p className="hint">
            Green markings show detected lanes. Bounding boxes and labels
            show detected obstacles and potholes. Use the video controls
            to play, pause and seek.
          </p>

          <div className="miniStat">
            <b>{data.frames_processed || 0}</b>
            <span>Frames analysed</span>
          </div>
        </div>
      )}

      {/* Display detection results */}
      {data.detections?.length ? (
        <div className="resultList">
          {data.detections.map((d, i) => (
            <div className="resultItem" key={i}>
              <b>{d.type}</b>
              <span>{d.label}</span>
              <small>
                {d.confidence != null
                  ? Math.round(d.confidence * 100) + '%'
                  : '—'}
              </small>
            </div>
          ))}
        </div>
      ) : (
        <div className="empty">
          No model detections returned.
        </div>
      )}

      {isVideo && !data.annotated_video_url && (
        <div className="empty">
          Annotated video is not available in this response.
        </div>
      )}
    </div>
  );
}
