declare module '@mkkellogg/gaussian-splats-3d' {
  import type * as THREE from 'three';

  export enum SceneFormat {
    Splat = 0,
    KSplat = 1,
    Ply = 2,
    Spz = 3,
  }

  export enum SceneRevealMode {
    Default = 0,
    Gradual = 1,
    Instant = 2,
  }

  export interface DropInViewerOptions {
    sharedMemoryForWorkers?: boolean;
    gpuAcceleratedSort?: boolean;
    integerBasedSort?: boolean;
    antialiased?: boolean;
    splatAlphaRemovalThreshold?: number;
    sceneRevealMode?: SceneRevealMode;
    halfPrecisionCovariancesOnGPU?: boolean;
    kernel2DSize?: number;
    dynamicScene?: boolean;
  }

  export interface AddSplatSceneOptions {
    format?: SceneFormat;
    showLoadingUI?: boolean;
    splatAlphaRemovalThreshold?: number;
    position?: [number, number, number];
    rotation?: [number, number, number, number];
    scale?: [number, number, number];
    onProgress?: (percent: number, percentLabel: string, loaderStatus: number) => void;
  }

  export class DropInViewer extends THREE.Group {
    constructor(options?: DropInViewerOptions);
    addSplatScene(path: string, options?: AddSplatSceneOptions): Promise<void>;
    removeSplatScene(index: number, showLoadingUI?: boolean): Promise<void>;
    getSceneCount(): number;
    dispose(): Promise<void>;
  }
}
