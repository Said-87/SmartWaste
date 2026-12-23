// Streamlit renders this component for each prediction. Keep the video track
// and controls alive until the user stops or leaves the live tab.
function createCamera(root, size) {
  const video = root.querySelector("video")
  const button = root.querySelector("button")
  const select = root.querySelector("select")
  const label = root.querySelector("span")
  const alert = root.querySelector("[role=alert]")
  const canvas = document.createElement("canvas")
  canvas.width = canvas.height = size
  const ctx = canvas.getContext("2d")
  let active = false, generation = 0, pending = null, timer, send

  async function listCameras() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices()
      const current = video.srcObject?.getVideoTracks()[0]?.getSettings().deviceId || select.value
      const cameras = devices.filter(d => d.kind === "videoinput" && d.deviceId)
      if (!cameras.length) return
      select.replaceChildren(...cameras.map((d, i) =>
        new Option(d.label || "Camera " + (i + 1), d.deviceId)))
      if (cameras.some(d => d.deviceId === current)) select.value = current
    } catch {
      // Some browsers only expose the default device until access is granted.
    }
  }

  function stop(message = "", notify = true) {
    generation++
    active = false
    pending = null
    clearTimeout(timer)
    video.srcObject?.getTracks().forEach(track => track.stop())
    video.srcObject = null
    video.parentElement.hidden = true
    button.textContent = "Start camera"
    alert.textContent = message
    if (notify) send("sample", {reset: true})
  }

  function capture(first = false) {
    if (!active || pending !== null) return
    if (video.readyState < 2 || document.hidden) {
      timer = setTimeout(() => capture(first), 300)
      return
    }
    // The preview uses object-fit: cover in a 4:3 box. Its guide occupies
    // 80% of the displayed height, even on a widescreen or portrait camera.
    const w = video.videoWidth, h = video.videoHeight
    const side = Math.min(h, w * 0.75) * 0.8
    ctx.drawImage(video, (w - side) / 2, (h - side) / 2, side, side, 0, 0, size, size)
    pending = crypto.randomUUID()
    send("sample", {id: pending, reset: first, jpeg: canvas.toDataURL("image/jpeg", 0.92).split(",")[1]})
    timer = setTimeout(() => stop("Prediction timed out. Start the camera again."), 30000)
  }

  async function start() {
    const token = ++generation
    active = true
    alert.textContent = ""
    button.textContent = "Stop camera"
    label.textContent = "Starting camera…"
    video.parentElement.hidden = false
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          width: {ideal: 960}, height: {ideal: 720}, frameRate: {ideal: 24},
          ...(select.value ? {deviceId: {exact: select.value}} : {})
        }
      })
      // The permission prompt can resolve after Stop or after switching tabs.
      if (token !== generation) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      video.srcObject = stream
      stream.getVideoTracks()[0].onended = () => {
        if (token === generation) stop("Camera disconnected. Reconnect it and start again.")
      }
      listCameras()
      await video.play()
      if (token !== generation) return
      label.textContent = "Analyzing first frame…"
      capture(true)
    } catch (err) {
      if (token !== generation) return
      const messages = {
        NotAllowedError: "Allow camera access in the browser and system privacy settings, then try again.",
        NotFoundError: "No camera found. Connect a camera and try again.",
        NotReadableError: "Camera unavailable. Close other camera apps or select another camera.",
        OverconstrainedError: "The selected camera is unavailable. Try another device."
      }
      stop(messages[err.name] || "Could not start video. Check your camera and try again.")
      listCameras()
    }
  }

  if (!navigator.mediaDevices?.getUserMedia || !window.isSecureContext) {
    alert.textContent = "Camera access requires a supported browser on localhost or HTTPS."
    button.disabled = true
  } else {
    listCameras()
    button.onclick = () => active ? stop() : start()
    select.onchange = () => {
      if (active) {
        stop()
        start()
      }
    }
  }
  const release = () => stop("", false)
  // Streamlit can hide the tab before the server finishes unmounting it.
  const visibility = new ResizeObserver(() => {
    if (active && !video.getClientRects().length) release()
  })
  visibility.observe(video)
  window.addEventListener("pagehide", release)
  return {
    update(data, trigger) {
      send = trigger
      if (pending !== null && pending === data.id) {
        clearTimeout(timer)
        pending = null
        label.textContent = data.label
        timer = setTimeout(capture, data.warming ? 750 : 180)
      }
    },
    dispose() {
      visibility.disconnect()
      window.removeEventListener("pagehide", release)
      release()
    }
  }
}

export default function ({parentElement, data, setTriggerValue}) {
  const video = parentElement.querySelector("video")
  video.camera ??= createCamera(parentElement, data.size)
  video.camera.update(data, setTriggerValue)
  return () => {
    video.camera.dispose()
    delete video.camera
  }
}
