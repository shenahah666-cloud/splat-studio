export type BuildMode = 'fast' | 'ultra';
export type PoseEngine = 'auto' | 'colmap' | 'vggt';
export type ViewportBg = 'black' | 'white' | 'studio';

export interface QAFrame {
  frame_id: string;
  batch: number;
  index: number;
  filename: string;
  source_name: string;
  sharpness: number;
  kept: boolean;
  enabled: boolean;
  registered?: boolean;
  part_label?: string;
  raw_url: string;
  masked_url?: string;
}

export interface JobQA {
  total_input: number;
  kept_count: number;
  rejected_count: number;
  blur_threshold: number;
  frames: QAFrame[];
}

export interface CoverageSector {
  name: string;
  count: number;
  status: 'good' | 'sparse' | 'missing';
}

export interface CoverageRadarData {
  sectors: CoverageSector[];
  top_count: number;
  top_status: 'good' | 'sparse' | 'missing';
  coverage_pct: number;
  suggestion: string;
}

export interface JobVersion {
  version: number;
  mode: BuildMode;
  pose_engine_used: string;
  reproj_error_px: number | null;
  frame_count: number;
  gaussian_count: number;
  pruned_floaters?: number;
  psnr: number | null;
  elapsed_sec: number;
  ply_url: string;
  splat_url: string | null;
  cameras_url: string | null;
  ply_size_mb?: number;
  splat_size_mb?: number;
  bbox_min?: [number, number, number];
  bbox_max?: [number, number, number];
  created_at: number;
}

export interface JobRecord {
  job_id: string;
  name: string;
  mode: BuildMode;
  remove_background: boolean;
  pose_engine: PoseEngine;
  pose_engine_used: string | null;
  reproj_error_px: number | null;
  coverage: CoverageRadarData | null;
  batch_count: number;
  versions: JobVersion[];
  status: 'running' | 'completed' | 'failed';
  stage: string;
  stage_label: string;
  progress: number;
  message: string;
  created_at: number;
  elapsed_sec: number;
  qa: JobQA | null;
  gaussian_count: number;
  pruned_floaters?: number;
  psnr: number | null;
  cameras_url: string | null;
  ply_url: string | null;
  splat_url: string | null;
  ply_size_mb?: number;
  splat_size_mb?: number;
  latest_preview_ply_url: string | null;
  bbox_min?: [number, number, number];
  bbox_max?: [number, number, number];
  error: string | null;
}

export interface CameraVizItem {
  id: number;
  name: string;
  part_label?: string;
  position: [number, number, number];
  forward: [number, number, number];
  up: [number, number, number];
  fov: number;
  aspect: number;
  raw_url: string;
  masked_url: string;
}

export interface CamerasVizPayload {
  centroid: [number, number, number];
  camera_up: [number, number, number];
  pose_engine_used?: string;
  reproj_error_px?: number | null;
  coverage?: CoverageRadarData;
  cameras: CameraVizItem[];
}

export interface HealthInfo {
  ok: boolean;
  cuda: boolean;
  gpu: string | null;
  compute_capability: string | null;
  torch: string;
  brush_ready: boolean;
  pycolmap_ready?: boolean;
}
