import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Box,
  Check,
  CheckCircle2,
  Cpu,
  Download,
  Film,
  FolderPlus,
  Gem,
  ImagePlus,
  Layers,
  Loader2,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  RefreshCw,
  RotateCcw,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import { SplatViewport } from './components/SplatViewport';
import { CoverageRadar } from './components/CoverageRadar';
import type {
  BuildMode,
  CamerasVizPayload,
  CameraVizItem,
  HealthInfo,
  JobRecord,
  JobVersion,
  PoseEngine,
  QAFrame,
  ViewportBg,
} from './types';

type SidebarTab = 'workspace' | 'frames' | 'library';
type FrameFilter = 'all' | 'aligned' | 'outlier' | 'disabled';

const MEDIA_EXT_RE = /\.(jpe?g|png|webp|bmp|jfif|tiff?|mp4|mov|avi|mkv|webm|m4v)$/i;
const ACCEPT_MEDIA_ATTR =
  'image/*,.jpg,.jpeg,.png,.webp,.jfif,.bmp,.tif,.tiff,video/*,.mp4,.mov,.avi,.mkv,.webm,.m4v';

const PIPELINE_STEPS = [
  { key: 'ingest', label: '挑帧' },
  { key: 'masking', label: '抠图' },
  { key: 'geometry', label: '对齐' },
  { key: 'training', label: '3DGS' },
  { key: 'completed', label: '完成' },
] as const;

function filterMediaFiles(files: FileList | File[]): File[] {
  return Array.from(files).filter(
    (f) => f.type.startsWith('image/') || f.type.startsWith('video/') || MEDIA_EXT_RE.test(f.name)
  );
}

function buildFilePreviews(files: File[]) {
  return files.slice(0, 12).map((f) => {
    const isVideo =
      f.type.startsWith('video/') || /\.(mp4|mov|avi|mkv|webm|m4v)$/i.test(f.name);
    const isImage = f.type.startsWith('image/') || (!isVideo && MEDIA_EXT_RE.test(f.name));
    return {
      name: f.name,
      isVideo,
      url: isImage ? URL.createObjectURL(f) : null,
    };
  });
}

function engineShortLabel(engine?: string | null): string {
  if (engine === 'pycolmap') return '标定';
  if (engine === 'vggt+ba') return '精修';
  return 'VGGT';
}

export function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const appendInputRef = useRef<HTMLInputElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<JobRecord | null>(null);
  const [activeVersionNum, setActiveVersionNum] = useState<number | null>(null);

  const [activeTab, setActiveTab] = useState<SidebarTab>('library');
  const [frameFilter, setFrameFilter] = useState<FrameFilter>('all');
  const [renamingJobId, setRenamingJobId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState('');

  const [pendingFiles, setPendingFiles] = useState<File[]>([]);
  const [appendPendingFiles, setAppendPendingFiles] = useState<File[]>([]);
  const [newDropHover, setNewDropHover] = useState(false);
  const [appendDropHover, setAppendDropHover] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const [projectName, setProjectName] = useState('');
  const [mode, setMode] = useState<BuildMode>('fast');
  const [poseEngine, setPoseEngine] = useState<PoseEngine>('auto');
  const [removeBg, setRemoveBg] = useState(true);
  const [submitting, setSubmitting] = useState(false);

  const [modelUrl, setModelUrl] = useState<string | null>(null);
  const [modelFormat, setModelFormat] = useState<'ply' | 'splat'>('ply');
  const [camerasPayload, setCamerasPayload] = useState<CamerasVizPayload | null>(null);
  const [selectedCameraId, setSelectedCameraId] = useState<number | null>(null);
  const [showMaskThumbs, setShowMaskThumbs] = useState(true);
  const [bg, setBg] = useState<ViewportBg>('black');
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastMsg(null);
      toastTimerRef.current = null;
    }, 2500);
  }, []);

  const pendingPreviews = useMemo(() => buildFilePreviews(pendingFiles), [pendingFiles]);
  const appendPreviews = useMemo(() => buildFilePreviews(appendPendingFiles), [appendPendingFiles]);

  useEffect(() => {
    return () => {
      pendingPreviews.forEach((p) => {
        if (p.url) URL.revokeObjectURL(p.url);
      });
    };
  }, [pendingPreviews]);

  useEffect(() => {
    return () => {
      appendPreviews.forEach((p) => {
        if (p.url) URL.revokeObjectURL(p.url);
      });
    };
  }, [appendPreviews]);

  const refreshJobs = useCallback(async () => {
    try {
      const r = await fetch('/api/jobs');
      const data = (await r.json()) as { jobs: JobRecord[] };
      setJobs(data.jobs || []);
      return data.jobs || [];
    } catch {
      return [];
    }
  }, []);

  const loadVersionAssets = useCallback((ver: JobVersion) => {
    setActiveVersionNum(ver.version);
    setSelectedCameraId(null);
    setModelUrl(ver.ply_url);
    setModelFormat('ply');
    if (ver.cameras_url) {
      fetch(ver.cameras_url)
        .then((r) => r.json())
        .then((data: CamerasVizPayload) => setCamerasPayload(data))
        .catch(() => setCamerasPayload(null));
    }
  }, []);

  const selectJob = useCallback(
    (job: JobRecord, switchToWorkspace = true) => {
      setActiveJobId(job.job_id);
      setActiveJob(job);
      setAppendPendingFiles([]);
      setSelectedCameraId(null);
      setFrameFilter('all');
      setRenamingJobId(null);
      if (switchToWorkspace) {
        setActiveTab('workspace');
      }

      if (job.versions && job.versions.length > 0) {
        const latestVer = job.versions[job.versions.length - 1];
        loadVersionAssets(latestVer);
        return;
      }

      setActiveVersionNum(null);
      if (job.ply_url) {
        setModelUrl(job.ply_url);
        setModelFormat('ply');
      } else if (job.latest_preview_ply_url) {
        setModelUrl(job.latest_preview_ply_url);
        setModelFormat('ply');
      } else {
        setModelUrl(null);
      }

      if (job.cameras_url) {
        fetch(job.cameras_url)
          .then((r) => r.json())
          .then((data: CamerasVizPayload) => setCamerasPayload(data))
          .catch(() => setCamerasPayload(null));
      } else {
        setCamerasPayload(null);
      }
    },
    [loadVersionAssets]
  );

  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((h: HealthInfo) => setHealth(h))
      .catch(() => {});

    refreshJobs().then((list) => {
      const firstDone = list.find((j) => j.status === 'completed') || list[0];
      if (firstDone) {
        selectJob(firstDone, true);
      } else {
        setActiveTab('library');
      }
    });
  }, [refreshJobs, selectJob]);

  // Poll active running job every 1s
  useEffect(() => {
    if (!activeJobId) return;
    if (activeJob?.status !== 'running') return;

    const timer = window.setInterval(async () => {
      try {
        const r = await fetch(`/api/jobs/${activeJobId}`);
        if (!r.ok) return;
        const updated = (await r.json()) as JobRecord;
        setActiveJob(updated);

        if (updated.cameras_url && !camerasPayload) {
          fetch(updated.cameras_url)
            .then((cr) => cr.json())
            .then((data: CamerasVizPayload) => setCamerasPayload(data))
            .catch(() => {});
        }

        if (updated.status === 'completed') {
          if (updated.versions && updated.versions.length > 0) {
            const latestVer = updated.versions[updated.versions.length - 1];
            loadVersionAssets(latestVer);
          } else if (updated.ply_url) {
            setModelUrl(updated.ply_url);
            setModelFormat('ply');
          }
          refreshJobs();
        } else if (updated.latest_preview_ply_url && updated.latest_preview_ply_url !== modelUrl) {
          setModelUrl(updated.latest_preview_ply_url);
          setModelFormat('ply');
        } else if (updated.status === 'failed') {
          refreshJobs();
        }
      } catch {
        // ignore transient network errors
      }
    }, 1000);

    return () => window.clearInterval(timer);
  }, [activeJob?.status, activeJobId, camerasPayload, loadVersionAssets, modelUrl, refreshJobs]);

  const handleAddFiles = useCallback(
    (files: FileList | File[] | null) => {
      if (!files || files.length === 0) return;
      const arr = filterMediaFiles(files);
      if (arr.length === 0) return;
      setPendingFiles((prev) => [...prev, ...arr]);
      if (!projectName && arr[0]) {
        setProjectName(arr[0].name.replace(/\.[^.]+$/, '').slice(0, 18));
      }
    },
    [projectName]
  );

  const handleStageAppendFiles = useCallback(
    (files: FileList | File[] | null) => {
      if (!files || files.length === 0 || !activeJob || activeJob.status === 'running') return;
      const arr = filterMediaFiles(files);
      if (arr.length === 0) return;
      setAppendPendingFiles((prev) => [...prev, ...arr]);
    },
    [activeJob]
  );

  const handleViewportMediaDrop = useCallback(
    (files: File[]) => {
      const media = filterMediaFiles(files);
      if (media.length === 0) return;
      if (activeJob && activeJob.qa && activeJob.status !== 'running') {
        setAppendPendingFiles((prev) => [...prev, ...media]);
        setSidebarOpen(true);
        setActiveTab('workspace');
        showToast(`已加入当前项目补拍队列 (+${media.length})`);
      } else {
        setPendingFiles((prev) => [...prev, ...media]);
        if (!projectName && media[0]) {
          setProjectName(media[0].name.replace(/\.[^.]+$/, '').slice(0, 18));
        }
        setSidebarOpen(true);
        setActiveTab('library');
        showToast(`已加入新建项目素材 (+${media.length})`);
      }
    },
    [activeJob, projectName, showToast]
  );

  useEffect(() => {
    const onWindowDragOver = (e: DragEvent) => {
      e.preventDefault();
    };
    const onWindowDrop = (e: DragEvent) => {
      e.preventDefault();
    };
    const onWindowPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) {
        return;
      }
      const pastedFiles: File[] = [];
      const items = e.clipboardData?.items;
      if (items) {
        for (let i = 0; i < items.length; i += 1) {
          const item = items[i];
          if (item.kind === 'file') {
            const f = item.getAsFile();
            if (f) pastedFiles.push(f);
          }
        }
      }
      if (pastedFiles.length === 0 && e.clipboardData?.files?.length) {
        pastedFiles.push(...Array.from(e.clipboardData.files));
      }
      if (pastedFiles.length > 0) {
        handleViewportMediaDrop(pastedFiles);
      }
    };

    window.addEventListener('dragover', onWindowDragOver);
    window.addEventListener('drop', onWindowDrop);
    window.addEventListener('paste', onWindowPaste);
    return () => {
      window.removeEventListener('dragover', onWindowDragOver);
      window.removeEventListener('drop', onWindowDrop);
      window.removeEventListener('paste', onWindowPaste);
    };
  }, [handleViewportMediaDrop]);

  const handleStartBuild = async () => {
    if (pendingFiles.length === 0 || submitting) return;
    setSubmitting(true);
    try {
      const form = new FormData();
      pendingFiles.forEach((f) => form.append('files', f));
      form.append('mode', mode);
      form.append('remove_background', String(removeBg));
      form.append('pose_engine', poseEngine);
      form.append('name', projectName.trim() || '未命名 3D 模型');

      const resp = await fetch('/api/jobs', { method: 'POST', body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '提交失败');
      }
      const data = (await resp.json()) as { job_id: string; job: JobRecord };
      setPendingFiles([]);
      setAppendPendingFiles([]);
      setProjectName('');
      setCamerasPayload(null);
      setModelUrl(null);
      setActiveVersionNum(null);
      setActiveJobId(data.job_id);
      setActiveJob(data.job);
      setActiveTab('workspace');
      refreshJobs();
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleAppendSubmit = async () => {
    if (appendPendingFiles.length === 0 || !activeJob || activeJob.status === 'running' || submitting) {
      return;
    }
    setSubmitting(true);
    try {
      const form = new FormData();
      appendPendingFiles.forEach((f) => form.append('files', f));
      form.append('mode', mode);
      form.append('remove_background', String(removeBg));
      form.append('pose_engine', poseEngine);

      const resp = await fetch(`/api/jobs/${activeJob.job_id}/append`, {
        method: 'POST',
        body: form,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '追加补拍失败');
      }
      const data = (await resp.json()) as { job: JobRecord };
      setAppendPendingFiles([]);
      setCamerasPayload(null);
      setActiveJob(data.job);
      refreshJobs();
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleRebuild = async () => {
    if (!activeJob || activeJob.status === 'running' || submitting) return;
    setSubmitting(true);
    try {
      const form = new FormData();
      form.append('mode', mode);
      form.append('remove_background', String(removeBg));
      form.append('pose_engine', poseEngine);

      const resp = await fetch(`/api/jobs/${activeJob.job_id}/rebuild`, {
        method: 'POST',
        body: form,
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '重新精雕失败');
      }
      const data = (await resp.json()) as { job: JobRecord };
      setCamerasPayload(null);
      setActiveJob(data.job);
      refreshJobs();
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleToggleFrame = async (frame: QAFrame) => {
    if (!activeJob || activeJob.status === 'running') return;
    try {
      const resp = await fetch(`/api/jobs/${activeJob.job_id}/frames/${frame.frame_id}`, {
        method: 'DELETE',
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '操作失败');
      }
      const data = (await resp.json()) as { job: JobRecord };
      setActiveJob(data.job);
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    }
  };

  const handleBulkFrames = async (action: 'enable_all' | 'disable_outliers') => {
    if (!activeJob || activeJob.status === 'running') return;
    try {
      const resp = await fetch(`/api/jobs/${activeJob.job_id}/frames/bulk`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '批量操作失败');
      }
      const data = (await resp.json()) as { job: JobRecord };
      setActiveJob(data.job);
      showToast(action === 'disable_outliers' ? '已批量停用异常偏离帧（点重精雕生效）' : '已全部启用');
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRenameJob = async (jobId: string, nextName: string) => {
    const cleaned = nextName.trim();
    if (!cleaned) return;
    try {
      const resp = await fetch(`/api/jobs/${jobId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: cleaned }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '重命名失败');
      }
      const data = (await resp.json()) as { job: JobRecord };
      setJobs((prev) => prev.map((j) => (j.job_id === jobId ? data.job : j)));
      if (activeJobId === jobId) {
        setActiveJob(data.job);
      }
      setRenamingJobId(null);
      showToast('项目名称已更新');
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDeleteJob = async (jobId: string, name: string) => {
    if (!window.confirm(`确定永久删除项目「${name}」及其所有版本文件吗？`)) return;
    try {
      const resp = await fetch(`/api/jobs/${jobId}`, { method: 'DELETE' });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || '删除失败');
      }
      const remaining = jobs.filter((j) => j.job_id !== jobId);
      setJobs(remaining);
      if (activeJobId === jobId) {
        if (remaining.length > 0) {
          selectJob(remaining[0], true);
        } else {
          setActiveJobId(null);
          setActiveJob(null);
          setActiveVersionNum(null);
          setCamerasPayload(null);
          setModelUrl(null);
          setActiveTab('library');
        }
      }
      showToast('已删除项目');
    } catch (err) {
      alert(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDropLocalModel = (file: File) => {
    const url = URL.createObjectURL(file);
    setActiveJobId(null);
    setActiveJob(null);
    setActiveVersionNum(null);
    setCamerasPayload(null);
    setSelectedCameraId(null);
    setModelFormat(file.name.toLowerCase().endsWith('.splat') ? 'splat' : 'ply');
    setModelUrl(url);
  };

  const handleSelectCamera = (cam: CameraVizItem | null) => {
    setSelectedCameraId(cam ? cam.id : null);
  };

  const handleClickThumbnail = (frame: QAFrame) => {
    if (camerasPayload) {
      const matched = camerasPayload.cameras.find((c) => c.raw_url === frame.raw_url);
      if (matched) {
        setSelectedCameraId(selectedCameraId === matched.id ? null : matched.id);
        return;
      }
    }
    setSelectedCameraId(selectedCameraId === frame.index ? null : frame.index);
  };

  const activeVersion = useMemo(() => {
    if (!activeJob?.versions || activeJob.versions.length === 0) return null;
    return (
      activeJob.versions.find((v) => v.version === activeVersionNum) ||
      activeJob.versions[activeJob.versions.length - 1]
    );
  }, [activeJob, activeVersionNum]);

  const canDownload = Boolean(
    activeJob && (activeJob.status === 'completed' || (activeJob.versions && activeJob.versions.length > 0))
  );
  const verQuery = activeVersion ? `?version=${activeVersion.version}` : '';
  const shownGaussians = activeVersion?.gaussian_count || activeJob?.gaussian_count || 0;
  const shownPrunedFloaters = activeVersion?.pruned_floaters ?? activeJob?.pruned_floaters ?? 0;
  const shownEngine = activeVersion?.pose_engine_used || activeJob?.pose_engine_used;
  const shownReproj = activeVersion?.reproj_error_px ?? activeJob?.reproj_error_px;
  const shownPlyMb = activeVersion?.ply_size_mb ?? activeJob?.ply_size_mb;
  const shownSplatMb = activeVersion?.splat_size_mb ?? activeJob?.splat_size_mb;
  const shownBboxMin = activeVersion?.bbox_min ?? activeJob?.bbox_min;
  const shownBboxMax = activeVersion?.bbox_max ?? activeJob?.bbox_max;
  const activeCoverage = camerasPayload?.coverage ?? activeJob?.coverage ?? null;

  const viewportStatusBadge = useMemo(() => {
    if (!activeJob) return null;
    const verTxt = activeVersion ? ` · v${activeVersion.version}` : '';
    const engTxt = shownEngine ? ` (${engineShortLabel(shownEngine)})` : '';
    const splatTxt = shownGaussians > 0 ? ` · ${shownGaussians.toLocaleString()} splats` : '';
    return `${activeJob.name}${verTxt}${engTxt}${splatTxt}`;
  }, [activeJob, activeVersion, shownEngine, shownGaussians]);

  const frameCounts = useMemo(() => {
    const all = activeJob?.qa?.frames || [];
    return {
      all: all.length,
      aligned: all.filter((f) => f.enabled !== false && f.registered !== false).length,
      outlier: all.filter((f) => f.enabled !== false && f.registered === false).length,
      disabled: all.filter((f) => f.enabled === false).length,
    };
  }, [activeJob]);

  const filteredFrames = useMemo(() => {
    const all = activeJob?.qa?.frames || [];
    if (frameFilter === 'aligned') {
      return all.filter((f) => f.enabled !== false && f.registered !== false);
    }
    if (frameFilter === 'outlier') {
      return all.filter((f) => f.enabled !== false && f.registered === false);
    }
    if (frameFilter === 'disabled') {
      return all.filter((f) => f.enabled === false);
    }
    return all;
  }, [activeJob, frameFilter]);

  const currentStageIdx = useMemo(() => {
    if (!activeJob) return -1;
    return PIPELINE_STEPS.findIndex((s) => s.key === activeJob.stage);
  }, [activeJob]);

  const renderBuildParamsCard = (compactLabel: string) => (
    <div className="rounded-xl bg-black/35 border border-white/10 p-2.5 space-y-2">
      <div className="flex items-center justify-between text-[11px] font-bold text-zinc-200">
        <span className="flex items-center gap-1.5">
          <SlidersHorizontal className="w-3.5 h-3.5 text-sky-400" />
          {compactLabel}
        </span>
        <button
          type="button"
          onClick={() => setRemoveBg((v) => !v)}
          className={`px-2 py-0.5 rounded-md text-[10px] font-semibold border flex items-center gap-1 cursor-pointer transition ${
            removeBg
              ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-300'
              : 'bg-zinc-900 border-white/10 text-zinc-400'
          }`}
        >
          <Scissors className="w-3 h-3" />
          {removeBg ? '去背景：开' : '去背景：关'}
        </button>
      </div>

      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          onClick={() => setMode('fast')}
          className={`p-2 rounded-lg border text-left cursor-pointer transition ${
            mode === 'fast'
              ? 'bg-sky-500/15 border-sky-400 text-white'
              : 'bg-white/[0.02] border-white/10 text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <div className="font-bold text-[11px] flex items-center gap-1">
            <Zap className="w-3 h-3 text-sky-400" /> 极速建模
          </div>
          <div className="text-[10px] opacity-80 mt-0.5">4500步 · ~45s</div>
        </button>

        <button
          type="button"
          onClick={() => setMode('ultra')}
          className={`p-2 rounded-lg border text-left cursor-pointer transition ${
            mode === 'ultra'
              ? 'bg-amber-500/15 border-amber-400 text-white'
              : 'bg-white/[0.02] border-white/10 text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <div className="font-bold text-[11px] flex items-center gap-1">
            <Gem className="w-3 h-3 text-amber-400" /> 极致精雕
          </div>
          <div className="text-[10px] opacity-80 mt-0.5">9500步 · ~120s</div>
        </button>
      </div>

      <div className="grid grid-cols-3 gap-1 bg-black/40 p-1 rounded-lg border border-white/10">
        {(
          [
            ['auto', '自动优选'],
            ['colmap', '精密标定'],
            ['vggt', '转盘免标'],
          ] as Array<[PoseEngine, string]>
        ).map(([eng, label]) => (
          <button
            key={eng}
            type="button"
            onClick={() => setPoseEngine(eng)}
            className={`py-1 rounded-md text-[11px] font-semibold cursor-pointer transition ${
              poseEngine === eng
                ? 'bg-sky-500/25 text-sky-200 border border-sky-400/40'
                : 'text-zinc-400 hover:text-white'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
    </div>
  );

  return (
    <div className="h-screen w-screen overflow-hidden bg-[#09090B] text-zinc-100 flex flex-col p-2.5 md:p-3 gap-2.5">
      {toastMsg && (
        <div className="pointer-events-none fixed top-16 left-1/2 -translate-x-1/2 z-50 studio-panel px-3.5 py-1.5 rounded-xl border border-emerald-400/40 bg-emerald-500/20 text-emerald-100 text-xs font-semibold shadow-xl">
          {toastMsg}
        </div>
      )}

      {/* Top Bar */}
      <header className="studio-panel rounded-2xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-2.5 shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-sky-400 to-indigo-500 flex items-center justify-center text-zinc-950 font-black">
            <Box className="w-4 h-4" />
          </div>
          <div>
            <div className="font-black text-sm tracking-tight text-white flex items-center gap-2">
              <span>SplatStudio</span>
              <span className="text-[11px] font-mono text-sky-400 font-semibold">
                3DGS HIGH-PRECISION STUDIO
              </span>
            </div>
            <div className="text-[11px] text-zinc-400 hidden sm:block">
              多次补拍 · 前景亚像素精标 + BA防糊 · 视角盲区诊断 · 噪点清洗导出
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setSidebarOpen((v) => !v)}
            className="px-2.5 py-1.5 rounded-xl bg-white/[0.06] hover:bg-white/[0.12] border border-white/10 text-xs font-semibold text-zinc-200 flex items-center gap-1.5 cursor-pointer transition"
          >
            {sidebarOpen ? (
              <>
                <PanelLeftClose className="w-3.5 h-3.5 text-sky-400" />
                <span className="hidden sm:inline">收起侧栏</span>
              </>
            ) : (
              <>
                <PanelLeftOpen className="w-3.5 h-3.5 text-sky-400" />
                <span className="hidden sm:inline">展开侧栏</span>
              </>
            )}
          </button>

          {health && (
            <div className="hidden xl:flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-white/[0.04] border border-white/10 text-[11px] font-mono">
              <Cpu className="w-3.5 h-3.5 text-emerald-400" />
              <span className="text-zinc-300">{health.gpu || 'GPU'}</span>
              {health.pycolmap_ready && <span className="text-sky-300">· pycolmap</span>}
            </div>
          )}

          {/* Top-Right Delivery Download Buttons */}
          <a
            href={
              canDownload && activeJob
                ? `/api/jobs/${activeJob.job_id}/download/ply${verQuery}`
                : undefined
            }
            className={`px-3 py-1.5 rounded-xl text-xs font-bold flex items-center gap-1.5 border transition ${
              canDownload
                ? 'bg-sky-600 hover:bg-sky-500 text-white border-sky-400 cursor-pointer shadow-lg shadow-sky-500/20'
                : 'bg-white/[0.03] text-zinc-500 border-white/10 pointer-events-none'
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            <span>
              下载 .PLY{activeVersion ? ` v${activeVersion.version}` : ''}
              {shownPlyMb ? ` (${shownPlyMb}MB)` : ''}
            </span>
          </a>

          <a
            href={
              canDownload && activeJob
                ? `/api/jobs/${activeJob.job_id}/download/splat${verQuery}`
                : undefined
            }
            className={`px-3 py-1.5 rounded-xl text-xs font-bold flex items-center gap-1.5 border transition ${
              canDownload
                ? 'bg-white/[0.08] hover:bg-white/[0.15] text-white border-white/20 cursor-pointer'
                : 'bg-white/[0.03] text-zinc-500 border-white/10 pointer-events-none'
            }`}
          >
            <Download className="w-3.5 h-3.5" />
            <span>下载 .SPLAT{shownSplatMb ? ` (${shownSplatMb}MB)` : ''}</span>
          </a>
        </div>
      </header>

      {/* Main Content */}
      <div className="flex-1 min-h-0 flex flex-col md:flex-row gap-2.5">
        {/* Left Clean 3-Tab Workspace Sidebar */}
        {sidebarOpen && (
          <aside className="order-2 md:order-1 studio-panel rounded-2xl w-full md:w-[340px] lg:w-[380px] max-h-[46vh] md:max-h-none md:h-full shrink-0 flex flex-col overflow-hidden">
            {/* Explicit Top Navigation Tabs */}
            <nav className="grid grid-cols-3 gap-1 p-2 border-b border-white/10 bg-black/30 shrink-0">
              <button
                type="button"
                onClick={() => setActiveTab('workspace')}
                className={`py-2 px-2 rounded-xl text-xs font-bold flex items-center justify-center gap-1.5 cursor-pointer transition ${
                  activeTab === 'workspace'
                    ? 'bg-sky-500/20 text-sky-200 border border-sky-400/40'
                    : 'text-zinc-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <SlidersHorizontal className="w-3.5 h-3.5" />
                <span>工作台</span>
              </button>

              <button
                type="button"
                onClick={() => setActiveTab('frames')}
                className={`py-2 px-2 rounded-xl text-xs font-bold flex items-center justify-center gap-1.5 cursor-pointer transition ${
                  activeTab === 'frames'
                    ? 'bg-sky-500/20 text-sky-200 border border-sky-400/40'
                    : 'text-zinc-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                <span>素材池 ({frameCounts.all})</span>
              </button>

              <button
                type="button"
                onClick={() => setActiveTab('library')}
                className={`py-2 px-2 rounded-xl text-xs font-bold flex items-center justify-center gap-1.5 cursor-pointer transition ${
                  activeTab === 'library'
                    ? 'bg-sky-500/20 text-sky-200 border border-sky-400/40'
                    : 'text-zinc-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                <FolderPlus className="w-3.5 h-3.5" />
                <span>新建/库 ({jobs.length})</span>
              </button>
            </nav>

            {/* Tab Content Body */}
            <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
              {/* TAB 1: WORKSPACE */}
              {activeTab === 'workspace' && (
                <>
                  {!activeJob ? (
                    <div className="rounded-xl bg-black/35 border border-white/10 p-6 text-center space-y-3">
                      <div className="text-sm font-bold text-zinc-200">尚未选中 3D 建模项目</div>
                      <p className="text-xs text-zinc-400 leading-relaxed">
                        拖入多张环拍图片或一段 10–20 秒视频创建模型，或从已建模型库打开历史项目。
                      </p>
                      <button
                        type="button"
                        onClick={() => setActiveTab('library')}
                        className="px-4 py-2 rounded-xl bg-sky-600 hover:bg-sky-500 text-white text-xs font-bold cursor-pointer transition"
                      >
                        前往新建 / 模型库
                      </button>
                    </div>
                  ) : (
                    <>
                      {/* Project Header with Inline Rename & Delete */}
                      <div className="rounded-xl bg-black/45 border border-white/10 p-3 space-y-2.5">
                        {renamingJobId === activeJob.job_id ? (
                          <div className="flex items-center gap-1.5">
                            <input
                              type="text"
                              value={renameDraft}
                              onChange={(e) => setRenameDraft(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') handleRenameJob(activeJob.job_id, renameDraft);
                                if (e.key === 'Escape') setRenamingJobId(null);
                              }}
                              autoFocus
                              className="flex-1 min-w-0 rounded-lg bg-zinc-900 border border-sky-400/60 px-2.5 py-1 text-xs text-white focus:outline-none"
                            />
                            <button
                              type="button"
                              onClick={() => handleRenameJob(activeJob.job_id, renameDraft)}
                              className="p-1.5 rounded-lg bg-emerald-500/20 text-emerald-300 hover:bg-emerald-500/35 cursor-pointer"
                              title="保存名称"
                            >
                              <Check className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => setRenamingJobId(null)}
                              className="p-1.5 rounded-lg bg-white/[0.06] text-zinc-400 hover:text-white cursor-pointer"
                              title="取消"
                            >
                              <X className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        ) : (
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-1.5 min-w-0">
                              <span className="text-xs font-bold text-white truncate">
                                {activeJob.name}
                              </span>
                              <button
                                type="button"
                                onClick={() => {
                                  setRenamingJobId(activeJob.job_id);
                                  setRenameDraft(activeJob.name);
                                }}
                                title="重命名项目"
                                className="p-1 rounded hover:bg-white/10 text-zinc-400 hover:text-sky-300 cursor-pointer shrink-0"
                              >
                                <Pencil className="w-3 h-3" />
                              </button>
                            </div>
                            <div className="flex items-center gap-2 shrink-0">
                              <span className="text-[11px] font-mono text-sky-300">
                                {activeJob.elapsed_sec.toFixed(1)}s
                              </span>
                              {activeJob.status !== 'running' && (
                                <button
                                  type="button"
                                  onClick={() => handleDeleteJob(activeJob.job_id, activeJob.name)}
                                  title="删除项目"
                                  className="p-1 rounded hover:bg-rose-500/20 text-zinc-500 hover:text-rose-400 cursor-pointer"
                                >
                                  <Trash2 className="w-3.5 h-3.5" />
                                </button>
                              )}
                            </div>
                          </div>
                        )}

                        {/* Version Switcher Pills */}
                        {activeJob.versions && activeJob.versions.length > 0 && (
                          <div className="flex flex-wrap gap-1.5">
                            {activeJob.versions.map((ver) => {
                              const isVerActive = activeVersion?.version === ver.version;
                              return (
                                <button
                                  key={ver.version}
                                  type="button"
                                  onClick={() => loadVersionAssets(ver)}
                                  className={`px-2 py-1 rounded-lg text-[10px] font-mono border cursor-pointer transition ${
                                    isVerActive
                                      ? 'bg-sky-500/25 border-sky-400 text-sky-200 font-bold'
                                      : 'bg-white/[0.03] border-white/10 text-zinc-400 hover:text-white'
                                  }`}
                                >
                                  v{ver.version} · {ver.frame_count}图 · {engineShortLabel(ver.pose_engine_used)}
                                </button>
                              );
                            })}
                          </div>
                        )}

                        {/* 5-Stage Pipeline Steps Bar */}
                        <div className="grid grid-cols-5 gap-1 pt-0.5">
                          {PIPELINE_STEPS.map((step, sIdx) => {
                            const isDone =
                              activeJob.status === 'completed' ||
                              (currentStageIdx > sIdx && currentStageIdx !== -1);
                            const isCur = activeJob.status === 'running' && currentStageIdx === sIdx;
                            return (
                              <div
                                key={step.key}
                                className={`text-center py-0.5 rounded text-[9px] font-semibold border ${
                                  isDone
                                    ? 'bg-emerald-500/15 border-emerald-400/35 text-emerald-300'
                                    : isCur
                                      ? 'bg-sky-500/20 border-sky-400/50 text-sky-200'
                                      : 'bg-white/[0.02] border-white/5 text-zinc-500'
                                }`}
                              >
                                {step.label}
                              </div>
                            );
                          })}
                        </div>

                        <div className="flex items-center justify-between text-[11px]">
                          <span className="text-zinc-300 font-semibold">{activeJob.stage_label}</span>
                          <span className="font-mono text-zinc-400">{activeJob.progress}%</span>
                        </div>

                        <div className="w-full h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                          <div
                            className={`h-full transition-all duration-300 ${
                              activeJob.status === 'failed'
                                ? 'bg-rose-500'
                                : activeJob.status === 'completed'
                                  ? 'bg-emerald-400'
                                  : 'bg-sky-400'
                            }`}
                            style={{ width: `${activeJob.progress}%` }}
                          />
                        </div>

                        <div className="text-[11px] text-zinc-400 leading-snug">{activeJob.message}</div>

                        {/* Clean 3-Metric Telemetry Grid */}
                        <div className="grid grid-cols-3 gap-1.5">
                          <div className="rounded-lg bg-white/[0.03] px-2 py-1.5">
                            <div className="text-[9px] text-zinc-500">有效高斯</div>
                            <div className="text-[11px] font-mono font-bold text-white">
                              {shownGaussians > 0 ? shownGaussians.toLocaleString() : '--'}
                            </div>
                            {shownPrunedFloaters > 0 && (
                              <div className="text-[9px] text-emerald-400/90 font-mono">
                                已清噪 {shownPrunedFloaters.toLocaleString()}
                              </div>
                            )}
                          </div>
                          <div className="rounded-lg bg-white/[0.03] px-2 py-1.5">
                            <div className="text-[9px] text-zinc-500">位姿精度</div>
                            <div className="text-[11px] font-mono font-bold text-sky-300">
                              {(shownEngine === 'pycolmap' || shownEngine === 'vggt+ba') &&
                              shownReproj !== null
                                ? `${shownReproj}px`
                                : shownEngine === 'vggt'
                                  ? 'VGGT'
                                  : '--'}
                            </div>
                          </div>
                          <div className="rounded-lg bg-white/[0.03] px-2 py-1.5">
                            <div className="text-[9px] text-zinc-500">360° 覆盖</div>
                            <div className="text-[11px] font-mono font-bold text-emerald-300">
                              {activeCoverage ? `${activeCoverage.coverage_pct}%` : '--'}
                            </div>
                          </div>
                        </div>
                      </div>

                      {/* Explicit Reconstruction Parameters + Append & Rebuild */}
                      {activeJob.status !== 'running' && activeJob.qa && (
                        <>
                          {renderBuildParamsCard('下次补拍 / 重精雕参数')}

                          <div className="space-y-2">
                            <input
                              ref={appendInputRef}
                              type="file"
                              multiple
                              accept={ACCEPT_MEDIA_ATTR}
                              className="hidden"
                              onChange={(e) => {
                                handleStageAppendFiles(e.target.files);
                                e.target.value = '';
                              }}
                            />

                            <div
                              onClick={() => appendInputRef.current?.click()}
                              onDragEnter={(e) => {
                                e.preventDefault();
                                setAppendDropHover(true);
                              }}
                              onDragOver={(e) => {
                                e.preventDefault();
                                if (!appendDropHover) setAppendDropHover(true);
                              }}
                              onDragLeave={(e) => {
                                if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                                  setAppendDropHover(false);
                                }
                              }}
                              onDrop={(e) => {
                                e.preventDefault();
                                setAppendDropHover(false);
                                handleStageAppendFiles(e.dataTransfer.files);
                              }}
                              className={`rounded-xl border border-dashed p-2.5 text-center cursor-pointer transition ${
                                appendDropHover
                                  ? 'border-emerald-400 bg-emerald-500/20'
                                  : 'border-emerald-400/40 bg-emerald-500/[0.06] hover:bg-emerald-500/15 hover:border-emerald-400/70'
                              }`}
                            >
                              <div className="flex items-center justify-center gap-1.5 text-emerald-300 font-bold text-[11px]">
                                <Plus className="w-3.5 h-3.5" />
                                <span>拖拽微信图片/视频到此处，或点击选择补拍素材</span>
                              </div>
                              <div className="text-[10px] text-zinc-400 mt-0.5">
                                支持分批拖入或按 Ctrl+V 粘贴，建议同桌面同光线补齐盲区角度
                              </div>
                            </div>

                            {appendPendingFiles.length > 0 && (
                              <div className="rounded-xl bg-zinc-950/70 border border-emerald-400/30 p-2 space-y-2">
                                <div className="flex items-center justify-between text-[11px]">
                                  <span className="font-semibold text-emerald-300">
                                    待追加补拍 ({appendPendingFiles.length} 个素材)
                                  </span>
                                  <button
                                    type="button"
                                    onClick={() => setAppendPendingFiles([])}
                                    className="text-[10px] text-zinc-400 hover:text-rose-400 flex items-center gap-1 cursor-pointer"
                                  >
                                    <Trash2 className="w-3 h-3" /> 清空
                                  </button>
                                </div>

                                <div className="grid grid-cols-4 gap-1.5">
                                  {appendPreviews.map((item, idx) => (
                                    <div
                                      key={`${item.name}-${idx}`}
                                      className="group relative rounded-lg overflow-hidden border border-white/10 bg-zinc-900 aspect-square flex items-center justify-center"
                                    >
                                      {item.url ? (
                                        <img
                                          src={item.url}
                                          alt={item.name}
                                          className="w-full h-full object-cover"
                                        />
                                      ) : (
                                        <div className="flex flex-col items-center text-[9px] text-emerald-300 px-1 text-center">
                                          <Film className="w-4 h-4 mb-0.5" />
                                          <span className="truncate w-full">视频</span>
                                        </div>
                                      )}
                                      <button
                                        type="button"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          setAppendPendingFiles((prev) =>
                                            prev.filter((_, i) => i !== idx)
                                          );
                                        }}
                                        title="移除此补拍文件"
                                        className="opacity-0 group-hover:opacity-100 absolute top-0.5 right-0.5 w-4 h-4 rounded-full bg-black/80 hover:bg-rose-500 text-white flex items-center justify-center cursor-pointer transition"
                                      >
                                        <X className="w-2.5 h-2.5" />
                                      </button>
                                    </div>
                                  ))}
                                  {appendPendingFiles.length > 12 && (
                                    <div className="rounded-lg border border-white/10 bg-zinc-900 aspect-square flex items-center justify-center text-[11px] font-mono text-zinc-400">
                                      +{appendPendingFiles.length - 12}
                                    </div>
                                  )}
                                </div>

                                <button
                                  type="button"
                                  disabled={submitting}
                                  onClick={handleAppendSubmit}
                                  className="w-full py-2 px-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 text-zinc-950 font-black text-xs flex items-center justify-center gap-1.5 cursor-pointer transition"
                                >
                                  {submitting ? (
                                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                  ) : (
                                    <Sparkles className="w-3.5 h-3.5" />
                                  )}
                                  <span>
                                    合并这 {appendPendingFiles.length} 个素材并重建 v
                                    {(activeJob.versions?.length || 0) + 1}
                                  </span>
                                </button>
                              </div>
                            )}

                            <button
                              type="button"
                              disabled={submitting}
                              onClick={handleRebuild}
                              className="w-full py-2 px-2 rounded-xl bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/40 text-amber-200 font-bold text-[11px] flex items-center justify-center gap-1 cursor-pointer transition"
                            >
                              <RefreshCw className="w-3.5 h-3.5" />
                              <span>用当前启用视角重精雕 ({frameCounts.aligned + frameCounts.outlier} 张)</span>
                            </button>
                          </div>
                        </>
                      )}

                      {activeCoverage && <CoverageRadar coverage={activeCoverage} />}
                    </>
                  )}
                </>
              )}

              {/* TAB 2: FRAMES QA MANAGER */}
              {activeTab === 'frames' && (
                <>
                  {!activeJob?.qa ? (
                    <div className="rounded-xl bg-black/35 border border-white/10 p-6 text-center text-xs text-zinc-400">
                      当前项目暂无素材帧，请先新建或选择一个已完成项目。
                    </div>
                  ) : (
                    <div className="space-y-3">
                      {/* QA Summary + Mask Toggle */}
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-bold text-zinc-200">
                          启用 {activeJob.qa.kept_count} · 剔除 {activeJob.qa.rejected_count} 模糊/重复
                        </span>
                        <button
                          type="button"
                          onClick={() => setShowMaskThumbs((v) => !v)}
                          className="text-[11px] px-2 py-0.5 rounded-lg bg-white/[0.07] hover:bg-white/[0.12] text-sky-300 font-semibold cursor-pointer"
                        >
                          {showMaskThumbs ? '显示：抠图' : '显示：原图'}
                        </button>
                      </div>

                      {/* Filter Pills */}
                      <div className="grid grid-cols-4 gap-1 bg-black/35 p-1 rounded-xl border border-white/10 text-[10px]">
                        {(
                          [
                            ['all', `全部 ${frameCounts.all}`],
                            ['aligned', `对齐 ${frameCounts.aligned}`],
                            ['outlier', `偏离 ${frameCounts.outlier}`],
                            ['disabled', `停用 ${frameCounts.disabled}`],
                          ] as Array<[FrameFilter, string]>
                        ).map(([fk, label]) => (
                          <button
                            key={fk}
                            type="button"
                            onClick={() => setFrameFilter(fk)}
                            className={`py-1 rounded-lg font-semibold cursor-pointer transition ${
                              frameFilter === fk
                                ? 'bg-sky-500/25 text-sky-200 border border-sky-400/40'
                                : 'text-zinc-400 hover:text-white'
                            }`}
                          >
                            {label}
                          </button>
                        ))}
                      </div>

                      {/* Bulk Actions */}
                      {activeJob.status !== 'running' && (
                        <div className="grid grid-cols-2 gap-1.5">
                          <button
                            type="button"
                            disabled={frameCounts.outlier === 0}
                            onClick={() => handleBulkFrames('disable_outliers')}
                            className="py-1.5 px-2 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 disabled:opacity-35 border border-rose-400/35 text-rose-200 text-[11px] font-semibold cursor-pointer transition"
                          >
                            停用偏离帧 ({frameCounts.outlier})
                          </button>
                          <button
                            type="button"
                            disabled={frameCounts.disabled === 0}
                            onClick={() => handleBulkFrames('enable_all')}
                            className="py-1.5 px-2 rounded-lg bg-white/[0.06] hover:bg-white/[0.12] disabled:opacity-35 border border-white/10 text-zinc-200 text-[11px] font-semibold cursor-pointer transition"
                          >
                            全部恢复启用
                          </button>
                        </div>
                      )}

                      {/* Spacious 3-Column Frame Grid */}
                      <div className="grid grid-cols-3 gap-2">
                        {filteredFrames.map((frame) => {
                          const isEnabled = frame.enabled !== false;
                          const src =
                            showMaskThumbs && frame.masked_url ? frame.masked_url : frame.raw_url;
                          return (
                            <div
                              key={frame.frame_id || frame.index}
                              className={`group relative rounded-xl overflow-hidden border aspect-square bg-zinc-900 transition ${
                                !isEnabled
                                  ? 'opacity-35 border-rose-500/40 grayscale'
                                  : frame.registered === false
                                    ? 'border-rose-400/70'
                                    : 'border-white/10 hover:border-sky-400'
                              }`}
                            >
                              <button
                                type="button"
                                onClick={() => handleClickThumbnail(frame)}
                                title={`批次B${frame.batch || 1} · 部位: ${frame.part_label || '待识别'} · 锐度${frame.sharpness}${frame.registered === false ? '（未对齐到当前版本）' : '（点击飞入该视角）'}`}
                                className="w-full h-full cursor-pointer block"
                              >
                                <img
                                  src={src}
                                  alt={frame.filename}
                                  className="w-full h-full object-cover"
                                />
                              </button>

                              {frame.registered === false ? (
                                <span
                                  title="该帧未对齐到当前重建模型"
                                  className="pointer-events-none absolute top-1 left-1 text-[9px] font-semibold bg-rose-600/90 text-white px-1.5 rounded"
                                >
                                  {frame.part_label || '未对齐'}
                                </span>
                              ) : frame.part_label ? (
                                <span className="pointer-events-none absolute top-1 left-1 text-[9px] font-semibold bg-emerald-600/85 text-white px-1.5 rounded max-w-[68px] truncate">
                                  {frame.part_label}
                                </span>
                              ) : null}

                              <span className="pointer-events-none absolute bottom-1 left-1 text-[9px] font-mono bg-black/75 text-sky-300 px-1 rounded">
                                B{frame.batch || 1}
                              </span>
                              <span className="pointer-events-none absolute bottom-1 right-1 text-[9px] font-mono bg-black/75 text-zinc-200 px-1 rounded">
                                #{frame.index + 1}
                              </span>

                              {activeJob.status !== 'running' && (
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    handleToggleFrame(frame);
                                  }}
                                  title={isEnabled ? '停用此帧' : '恢复启用此帧'}
                                  className="opacity-0 group-hover:opacity-100 absolute top-1 right-1 w-5 h-5 rounded-full bg-black/80 hover:bg-rose-500 text-white flex items-center justify-center cursor-pointer transition"
                                >
                                  {isEnabled ? (
                                    <X className="w-3 h-3" />
                                  ) : (
                                    <RotateCcw className="w-3 h-3" />
                                  )}
                                </button>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </>
              )}

              {/* TAB 3: NEW PROJECT & SAVED LIBRARY */}
              {activeTab === 'library' && (
                <div className="space-y-3.5">
                  <div>
                    <div className="flex items-center justify-between mb-1.5">
                      <span className="text-xs font-bold text-zinc-200">新建 3D 建模项目</span>
                      {pendingFiles.length > 0 && (
                        <button
                          type="button"
                          onClick={() => setPendingFiles([])}
                          className="text-[11px] text-zinc-400 hover:text-rose-400 flex items-center gap-1 cursor-pointer"
                        >
                          <Trash2 className="w-3 h-3" /> 清空
                        </button>
                      )}
                    </div>

                    <input
                      ref={fileInputRef}
                      type="file"
                      multiple
                      accept={ACCEPT_MEDIA_ATTR}
                      className="hidden"
                      onChange={(e) => {
                        handleAddFiles(e.target.files);
                        e.target.value = '';
                      }}
                    />

                    <div
                      onClick={() => fileInputRef.current?.click()}
                      onDragEnter={(e) => {
                        e.preventDefault();
                        setNewDropHover(true);
                      }}
                      onDragOver={(e) => {
                        e.preventDefault();
                        if (!newDropHover) setNewDropHover(true);
                      }}
                      onDragLeave={(e) => {
                        if (!e.currentTarget.contains(e.relatedTarget as Node)) {
                          setNewDropHover(false);
                        }
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        setNewDropHover(false);
                        handleAddFiles(e.dataTransfer.files);
                      }}
                      className={`rounded-xl border border-dashed p-3.5 text-center cursor-pointer transition ${
                        newDropHover
                          ? 'border-sky-400 bg-sky-500/15'
                          : 'border-white/20 hover:border-sky-400/60 bg-white/[0.02] hover:bg-sky-500/[0.04]'
                      }`}
                    >
                      <div className="flex items-center justify-center gap-2 text-sky-400 mb-1">
                        <ImagePlus className="w-4 h-4" />
                        <Film className="w-4 h-4" />
                      </div>
                      <div className="text-xs font-semibold text-zinc-200">
                        {pendingFiles.length > 0
                          ? `已选 ${pendingFiles.length} 个文件（可继续拖入或 Ctrl+V 粘贴）`
                          : '拖拽图片 / 环拍视频至此，或点击选择'}
                      </div>
                      <div className="text-[10px] text-zinc-500 mt-0.5">
                        同桌面同光线绕拍 16~28 张或 15 秒慢速视频，精度最高
                      </div>
                    </div>

                    {pendingFiles.length > 0 && (
                      <div className="mt-2.5 space-y-2">
                        <input
                          type="text"
                          value={projectName}
                          onChange={(e) => setProjectName(e.target.value)}
                          placeholder="模型名称（如：定制鼠标 / 航模）"
                          className="w-full rounded-lg bg-zinc-900 border border-white/10 px-3 py-1.5 text-xs text-white focus:border-sky-400 focus:outline-none"
                        />
                        <div className="grid grid-cols-4 gap-1.5">
                          {pendingPreviews.map((item, idx) => (
                            <div
                              key={`${item.name}-${idx}`}
                              className="group relative rounded-lg overflow-hidden border border-white/10 bg-zinc-900 aspect-square flex items-center justify-center"
                            >
                              {item.url ? (
                                <img
                                  src={item.url}
                                  alt={item.name}
                                  className="w-full h-full object-cover"
                                />
                              ) : (
                                <div className="flex flex-col items-center text-[9px] text-sky-300 px-1 text-center">
                                  <Film className="w-4 h-4 mb-0.5" />
                                  <span className="truncate w-full">视频</span>
                                </div>
                              )}
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  setPendingFiles((prev) => prev.filter((_, i) => i !== idx));
                                }}
                                title="移除此文件"
                                className="opacity-0 group-hover:opacity-100 absolute top-0.5 right-0.5 w-4 h-4 rounded-full bg-black/80 hover:bg-rose-500 text-white flex items-center justify-center cursor-pointer transition"
                              >
                                <X className="w-2.5 h-2.5" />
                              </button>
                            </div>
                          ))}
                          {pendingFiles.length > 12 && (
                            <div className="rounded-lg border border-white/10 bg-zinc-900 aspect-square flex items-center justify-center text-[11px] font-mono text-zinc-400">
                              +{pendingFiles.length - 12}
                            </div>
                          )}
                        </div>
                      </div>
                    )}
                  </div>

                  {renderBuildParamsCard('新建建模参数')}

                  <button
                    type="button"
                    disabled={pendingFiles.length === 0 || submitting}
                    onClick={handleStartBuild}
                    className="w-full py-2.5 rounded-xl bg-gradient-to-r from-sky-500 to-indigo-500 hover:from-sky-400 hover:to-indigo-400 disabled:opacity-40 text-white font-black text-xs flex items-center justify-center gap-1.5 cursor-pointer shadow-lg shadow-sky-500/20 transition"
                  >
                    {submitting ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <Sparkles className="w-4 h-4" />
                    )}
                    <span>开始新建 3D 重建</span>
                  </button>

                  {jobs.length > 0 && (
                    <div className="space-y-1.5 pt-3 border-t border-white/10">
                      <div className="text-xs font-bold text-zinc-400">
                        已建模型库 ({jobs.length})
                      </div>
                      <div className="space-y-1.5">
                        {jobs.map((j) => (
                          <div
                            key={j.job_id}
                            className={`rounded-xl border flex items-center justify-between gap-2 px-2.5 py-2 transition ${
                              j.job_id === activeJobId
                                ? 'bg-sky-500/15 border-sky-400/50 text-white'
                                : 'bg-white/[0.02] border-white/10 text-zinc-300 hover:border-white/25'
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => selectJob(j, true)}
                              className="min-w-0 flex-1 text-left cursor-pointer"
                            >
                              <div className="text-xs font-semibold truncate">{j.name}</div>
                              <div className="text-[10px] text-zinc-500 font-mono">
                                {j.versions?.length ? `v${j.versions.length} · ` : ''}
                                {j.gaussian_count > 0
                                  ? `${j.gaussian_count.toLocaleString()} splats`
                                  : j.stage_label}
                              </div>
                            </button>

                            <div className="flex items-center gap-1.5 shrink-0">
                              {j.status === 'completed' ? (
                                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                              ) : j.status === 'running' ? (
                                <Loader2 className="w-4 h-4 text-sky-400 animate-spin" />
                              ) : (
                                <span className="text-[10px] text-rose-400">失败</span>
                              )}

                              {j.status !== 'running' && (
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    handleDeleteJob(j.job_id, j.name);
                                  }}
                                  title="删除项目"
                                  className="p-1 rounded hover:bg-rose-500/20 text-zinc-500 hover:text-rose-400 cursor-pointer"
                                >
                                  <Trash2 className="w-3.5 h-3.5" />
                                </button>
                              )}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </aside>
        )}

        {/* Center 360° Pure Inspection Viewport */}
        <main className="order-1 md:order-2 flex-1 min-w-0 min-h-[50vh] md:min-h-0">
          <SplatViewport
            modelUrl={modelUrl}
            modelFormat={modelFormat}
            camerasPayload={camerasPayload}
            bboxMin={shownBboxMin}
            bboxMax={shownBboxMax}
            selectedCameraId={selectedCameraId}
            onSelectCamera={handleSelectCamera}
            onDropLocalModel={handleDropLocalModel}
            onDropMediaFiles={handleViewportMediaDrop}
            hasActiveProject={Boolean(activeJob && activeJob.qa && activeJob.status !== 'running')}
            statusBadge={viewportStatusBadge}
            bg={bg}
            onChangeBg={setBg}
          />
        </main>
      </div>
    </div>
  );
}

export default App;
