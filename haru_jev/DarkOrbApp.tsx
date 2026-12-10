import { FC, MutableRefObject, useCallback, useEffect, useRef, useState } from "react";
import processorUrl from "./audio-processor.ts?worker&url";
import { PlayoutProfile, setPlayoutProfile } from "./pages/Conversation/playoutProfile";
import { useSocket } from "./pages/Conversation/hooks/useSocket";
import { SocketContext } from "./pages/Conversation/SocketContext";
import { MediaContext } from "./pages/Conversation/MediaContext";
import { UserAudio } from "./pages/Conversation/components/UserAudio/UserAudio";
import { ServerAudio } from "./pages/Conversation/components/ServerAudio/ServerAudio";
import { AudioStats } from "./pages/Conversation/hooks/useServerAudio";
import { CardTemplate, DialogueCard, renderCard } from "./pages/Queue/card";

type ServerConfig = {
  default_language: string;
  card_templates: Record<string, CardTemplate>;
  card_presets: Record<string, { id: string; card: DialogueCard }[]>;
  webrtc?: boolean;
  playout: PlayoutProfile;
  default_references?: Record<string, { id: string; preview_url: string }>;
};

type OrbPalette = {
  glowInner: string;
  glowMid: string;
  bright: string;
  mid: string;
  deep: string;
  ribbonA: string;
  ribbonB: string;
};

const BLUE_PALETTE: OrbPalette = {
  glowInner: "rgba(56, 189, 248, 0.55)",
  glowMid: "rgba(37, 99, 235, 0.22)",
  bright: "#7dd3fc",
  mid: "#2563eb",
  deep: "#1e1b4b",
  ribbonA: "rgba(186, 230, 253, 0.48)",
  ribbonB: "rgba(56, 189, 248, 0.25)",
};

const RED_PALETTE: OrbPalette = {
  glowInner: "rgba(251, 113, 133, 0.55)",
  glowMid: "rgba(225, 29, 72, 0.22)",
  bright: "#fda4af",
  mid: "#e11d48",
  deep: "#3b0724",
  ribbonA: "rgba(255, 228, 230, 0.48)",
  ribbonB: "rgba(251, 113, 133, 0.25)",
};

const FluidOrb: FC<{ analyser: AnalyserNode | null; palette: OrbPalette; phaseOffset?: number }> = ({
  analyser,
  palette,
  phaseOffset = 0,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(analyser);
  analyserRef.current = analyser;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const CX = W / 2;
    const CY = H / 2;
    const R = W * 0.38;
    let energy = 0.08;
    let raf = 0;
    let buf: Uint8Array<ArrayBuffer> | null = null;

    const draw = (ms: number) => {
      const aNode = analyserRef.current;
      let target = 0.08;
      if (aNode) {
        if (!buf || buf.length !== aNode.frequencyBinCount) {
          buf = new Uint8Array(new ArrayBuffer(aNode.frequencyBinCount));
        }
        aNode.getByteTimeDomainData(buf);
        let sum = 0;
        for (let i = 0; i < buf.length; i++) {
          const d = (buf[i] - 128) / 128;
          sum += d * d;
        }
        target = Math.max(0.08, Math.min(1.0, 0.09 + Math.sqrt(sum / buf.length) * 5.2));
      }
      energy += (target - energy) * 0.14;
      const t = ms * 0.001 + phaseOffset;

      ctx.clearRect(0, 0, W, H);
      const glow = ctx.createRadialGradient(CX, CY, R * 0.2, CX, CY, R * (1.28 + energy * 0.22));
      glow.addColorStop(0, palette.glowInner);
      glow.addColorStop(0.65, palette.glowMid);
      glow.addColorStop(1, "rgba(5,4,13,0)");
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(CX, CY, R * 1.45, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      ctx.beginPath();
      const steps = 96;
      for (let i = 0; i <= steps; i++) {
        const ang = (i / steps) * Math.PI * 2;
        const wob =
          Math.sin(ang * 3 + t * 1.8) * (3 + energy * 18) +
          Math.cos(ang * 5 - t * 2.4) * (2 + energy * 10);
        const rad = R + wob;
        const x = CX + Math.cos(ang) * rad;
        const y = CY + Math.sin(ang) * rad;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.clip();

      const base = ctx.createRadialGradient(
        CX - R * 0.38,
        CY - R * 0.25,
        R * 0.05,
        CX + R * 0.15,
        CY + R * 0.2,
        R * 1.15,
      );
      base.addColorStop(0, "#ffffff");
      base.addColorStop(0.28, palette.bright);
      base.addColorStop(0.68, palette.mid);
      base.addColorStop(1, palette.deep);
      ctx.fillStyle = base;
      ctx.fillRect(0, 0, W, H);

      ctx.globalCompositeOperation = "screen";
      for (let r = 0; r < 3; r++) {
        ctx.beginPath();
        const phase = t * (1.1 + r * 0.45) + r * 2.1;
        for (let x = CX - R * 1.1; x <= CX + R * 1.1; x += 8) {
          const nx = (x - CX) / R;
          const y =
            CY +
            Math.sin(nx * 2.6 + phase) * (R * (0.22 + energy * 0.32)) +
            Math.cos(nx * 4.2 - phase * 1.3) * (R * (0.09 + energy * 0.14)) +
            (r - 1) * 28;
          if (x === CX - R * 1.1) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.lineTo(CX + R * 1.2, CY + R * 1.2);
        ctx.lineTo(CX - R * 1.2, CY + R * 1.2);
        ctx.closePath();
        const rg = ctx.createLinearGradient(CX - R, CY - R * 0.5, CX + R, CY + R);
        rg.addColorStop(0, palette.ribbonA);
        rg.addColorStop(0.5, palette.ribbonB);
        rg.addColorStop(1, "rgba(255,255,255,0)");
        ctx.fillStyle = rg;
        ctx.fill();
      }

      const rim = ctx.createRadialGradient(CX - R * 0.48, CY - R * 0.2, 2, CX - R * 0.35, CY - R * 0.1, R * 0.9);
      rim.addColorStop(0, "rgba(255,255,255,0.85)");
      rim.addColorStop(0.35, "rgba(255,255,255,0.18)");
      rim.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = rim;
      ctx.fillRect(0, 0, W, H);
      ctx.restore();

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [palette, phaseOffset]);

  return (
    <canvas
      ref={canvasRef}
      width={540}
      height={540}
      style={{ width: 270, height: 270, borderRadius: "50%", display: "block" }}
    />
  );
};

const chatURL = (sessionId: string) => {
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  const url = new URL(`${protocol}://${window.location.host}/api/chat`);
  url.searchParams.append("session_id", sessionId);
  return url.toString();
};

const ActiveHaruCall: FC<{
  sessionId: string;
  audioContext: MutableRefObject<AudioContext>;
  worklet: MutableRefObject<AudioWorkletNode>;
  onUserAnalyser: (a: AnalyserNode | null) => void;
  onModelAnalyser: (a: AnalyserNode | null) => void;
  onDelayMs: (ms: number | null) => void;
  onEnded: () => void;
}> = ({ sessionId, audioContext, worklet, onUserAnalyser, onModelAnalyser, onDelayMs, onEnded }) => {
  const getAudioStats = useRef<() => AudioStats>(() => ({
    playedAudioDuration: 0,
    missedAudioDuration: 0,
    totalAudioMessages: 0,
    delay: 0,
    minPlaybackDelay: 0,
    maxPlaybackDelay: 0,
  }));
  const audioStreamDestination = useRef<MediaStreamAudioDestinationNode>(
    audioContext.current.createMediaStreamDestination(),
  );
  const recordingMerger = useRef<ChannelMergerNode | null>(null);
  if (!recordingMerger.current) {
    audioStreamDestination.current.channelCount = 2;
    recordingMerger.current = audioContext.current.createChannelMerger(2);
    recordingMerger.current.connect(audioStreamDestination.current);
  }
  const micDuration = useRef<number>(0);
  const micClock = useRef({ pageAt: 0, captureLatency: 0 });
  const actualAudioPlayed = useRef<number>(0);
  const noop = useCallback(() => {}, []);

  const { isConnected, sendMessage, socket, start, stop } = useSocket({
    uri: chatURL(sessionId),
    onDisconnect: onEnded,
  });

  const stopRef = useRef(stop);
  stopRef.current = stop;

  useEffect(() => {
    start();
    return () => {
      stopRef.current();
      onUserAnalyser(null);
      onModelAnalyser(null);
      onDelayMs(null);
    };
  }, [start]);

  useEffect(() => {
    const id = window.setInterval(() => {
      const st = getAudioStats.current();
      if (st && typeof st.delay === "number" && Number.isFinite(st.delay) && st.totalAudioMessages > 0) {
        onDelayMs(Math.round(st.delay * 1000));
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [onDelayMs]);

  const setGetAudioStats = useCallback((cb: () => AudioStats) => {
    getAudioStats.current = cb;
  }, []);

  return (
    <SocketContext.Provider value={{ isConnected, sendMessage, socket }}>
      <MediaContext.Provider
        value={{
          startRecording: noop,
          stopRecording: noop,
          audioContext,
          worklet,
          audioStreamDestination,
          recordingMerger: recordingMerger as MutableRefObject<ChannelMergerNode>,
          micDuration,
          micClock,
          actualAudioPlayed,
        }}
      >
        <ServerAudio onAnalyser={onModelAnalyser} setGetAudioStats={setGetAudioStats} />
        <UserAudio onAnalyser={onUserAnalyser} />
      </MediaContext.Provider>
    </SocketContext.Provider>
  );
};

export const DarkOrbApp: FC = () => {
  const [config, setConfig] = useState<ServerConfig | null>(null);
  const [backendReady, setBackendReady] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [userAnalyser, setUserAnalyser] = useState<AnalyserNode | null>(null);
  const [modelAnalyser, setModelAnalyser] = useState<AnalyserNode | null>(null);
  const [delayMs, setDelayMs] = useState<number | null>(null);

  const audioContext = useRef<AudioContext | null>(null);
  const worklet = useRef<AudioWorkletNode | null>(null);

  useEffect(() => {
    let cancelled = false;
    const fetchCfg = async () => {
      try {
        const res = await fetch("/api/config", { cache: "no-store" });
        if (res.ok) {
          const data = (await res.json()) as ServerConfig;
          if (!cancelled) {
            setConfig(data);
            setPlayoutProfile(data.playout);
          }
        }
      } catch {
        // retry on next ready poll
      }
    };
    fetchCfg();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const res = await fetch("/api/ready", { cache: "no-store" });
        if (res.ok) {
          const st = (await res.json()) as { ready?: boolean };
          if (!cancelled) {
            const ready = st.ready === true;
            setBackendReady(ready);
            if (ready && !config) {
              const cRes = await fetch("/api/config", { cache: "no-store" });
              if (cRes.ok) {
                const cData = (await cRes.json()) as ServerConfig;
                if (!cancelled) {
                  setConfig(cData);
                  setPlayoutProfile(cData.playout);
                }
              }
            }
          }
        }
      } catch {
        // ignore transient errors
      }
    };
    poll();
    const timer = window.setInterval(poll, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [config]);

  const startProcessor = useCallback(async () => {
    if (!audioContext.current) {
      audioContext.current = new AudioContext({ sampleRate: 24000 });
    }
    const ctx = audioContext.current;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    if (!worklet.current) {
      try {
        worklet.current = new AudioWorkletNode(ctx, "haru-processor");
      } catch {
        await ctx.audioWorklet.addModule(processorUrl);
        worklet.current = new AudioWorkletNode(ctx, "haru-processor");
      }
      worklet.current.connect(ctx.destination);
    }
  }, []);

  const endCall = useCallback(() => {
    setSessionId(null);
    setUserAnalyser(null);
    setModelAnalyser(null);
    setDelayMs(null);
  }, []);

  const startCall = useCallback(async () => {
    if (sessionId) {
      endCall();
      return;
    }
    if (!backendReady || !config || isStarting) return;
    setIsStarting(true);
    try {
      await startProcessor();
      const probe = await navigator.mediaDevices.getUserMedia({ audio: true });
      probe.getTracks().forEach((t) => t.stop());
      const lang = config.default_language || "en";
      const template = config.card_templates[lang] || config.card_templates.en;
      const preset = config.card_presets[lang]?.[0]?.card || config.card_presets.en?.[0]?.card;
      const promptText = template && preset ? renderCard(preset, template) : "You are Haru, a helpful voice assistant.";
      const refId = config.default_references?.[lang]?.id || config.default_references?.en?.id || "";

      const resp = await fetch("/api/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          system_prompt: promptText,
          reference_audio_id: refId,
          guidance_scale: 1.5,
        }),
      });
      if (!resp.ok) {
        throw new Error(await resp.text());
      }
      const data = (await resp.json()) as { id: string };
      setSessionId(data.id);
    } catch (err) {
      console.error("startCall failed:", err);
      endCall();
    } finally {
      setIsStarting(false);
    }
  }, [sessionId, endCall, backendReady, config, isStarting, startProcessor]);

  const active = !!sessionId && !!audioContext.current && !!worklet.current;
  const btnText = !backendReady
    ? "Warming up GPU..."
    : isStarting
      ? "Connecting..."
      : active
        ? "End Call"
        : "Start Call";

  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: "1fr 390px",
        height: "100vh",
        width: "100vw",
        background: "radial-gradient(circle at 32% 45%, #100c29 0%, #05040d 68%)",
        color: "#eef0ff",
        fontFamily: '-apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif',
        overflow: "hidden",
      }}
    >
      {active && audioContext.current && worklet.current && (
        <ActiveHaruCall
          sessionId={sessionId}
          audioContext={audioContext as MutableRefObject<AudioContext>}
          worklet={worklet as MutableRefObject<AudioWorkletNode>}
          onUserAnalyser={setUserAnalyser}
          onModelAnalyser={setModelAnalyser}
          onDelayMs={setDelayMs}
          onEnded={endCall}
        />
      )}

      <main
        style={{
          position: "relative",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "28px 36px 32px",
        }}
      >
        <div style={{ width: "100%", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 10,
              fontSize: 14,
              letterSpacing: "0.08em",
              textTransform: "uppercase",
              color: "#8a8fb2",
              fontWeight: 600,
            }}
          >
            <span
              style={{
                width: 8,
                height: 8,
                borderRadius: "50%",
                background: backendReady ? "#22c55e" : "#f59e0b",
                boxShadow: backendReady ? "0 0 12px #22c55e" : "0 0 12px #f59e0b",
              }}
            />
            Haru · Stage 0
          </div>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: 72,
            flex: 1,
            width: "100%",
          }}
        >
          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 18 }}>
            <FluidOrb analyser={userAnalyser} palette={BLUE_PALETTE} phaseOffset={0} />
            <div
              style={{
                fontSize: 13,
                fontWeight: 600,
                letterSpacing: "0.1em",
                textTransform: "uppercase",
                display: "flex",
                alignItems: "center",
                gap: 8,
                color: "#7dd3fc",
              }}
            >
              <span style={{ width: 9, height: 9, borderRadius: "50%", background: "#38bdf8", boxShadow: "0 0 10px #38bdf8" }} />
              Speaker
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 18 }}>
            <FluidOrb analyser={modelAnalyser} palette={RED_PALETTE} phaseOffset={1.7} />
            <div
              style={{
                fontSize: 13,
                fontWeight: 600,
                letterSpacing: "0.1em",
                textTransform: "uppercase",
                display: "flex",
                alignItems: "center",
                gap: 8,
                color: "#fda4af",
              }}
            >
              <span style={{ width: 9, height: 9, borderRadius: "50%", background: "#fb7185", boxShadow: "0 0 10px #fb7185" }} />
              Haru
            </div>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            background: "rgba(14, 13, 28, 0.78)",
            border: "1px solid rgba(255, 255, 255, 0.08)",
            backdropFilter: "blur(14px)",
            padding: "10px 14px",
            borderRadius: 999,
          }}
        >
          <button
            onClick={startCall}
            disabled={!backendReady || isStarting}
            style={{
              border: "none",
              cursor: !backendReady || isStarting ? "not-allowed" : "pointer",
              opacity: !backendReady || isStarting ? 0.55 : 1,
              fontSize: 14,
              fontWeight: 600,
              padding: "12px 30px",
              borderRadius: 999,
              color: "#fff",
              background: active
                ? "linear-gradient(135deg, #e11d48, #fb7185)"
                : "linear-gradient(135deg, #2563eb, #38bdf8)",
              boxShadow: active
                ? "0 0 26px rgba(251, 113, 133, 0.55)"
                : "0 0 22px rgba(56, 189, 248, 0.35)",
              whiteSpace: "nowrap",
            }}
          >
            {btnText}
          </button>
        </div>
      </main>

      <aside
        style={{
          background: "rgba(14, 13, 28, 0.78)",
          borderLeft: "1px solid rgba(255, 255, 255, 0.08)",
          backdropFilter: "blur(18px)",
          padding: "26px 22px",
          display: "flex",
          flexDirection: "column",
          gap: 16,
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            borderBottom: "1px solid rgba(255, 255, 255, 0.08)",
            paddingBottom: 14,
          }}
        >
          <div style={{ fontSize: 15, fontWeight: 700, letterSpacing: "0.06em", textTransform: "uppercase" }}>
            Decisions
          </div>
          <div style={{ fontSize: 12, color: "#7dd3fc", fontVariantNumeric: "tabular-nums" }}>
            {delayMs !== null ? `${delayMs} ms` : "-- ms"}
          </div>
        </div>
        <div style={{ color: "#8a8fb2", fontSize: 13, lineHeight: 1.55 }}>
          Stage 0 baseline: official Haru server + flash-linear-attention + merged Phase 1B LoRA. Decisions (d1-Omni-2B)
          will be plugged in at Stage 1.
        </div>
      </aside>
    </div>
  );
};
