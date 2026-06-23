declare module 'cm-chessboard' {
  export interface ChessboardSpriteOptions {
    url?: string;
    cache?: boolean;
    aspectRatio?: number;
  }

  export interface ChessboardOptions {
    position?: string;
    orientation?: 'w' | 'b';
    responsive?: boolean;
    style?: {
      cssClass?: string;
      showCoordinates?: boolean;
      borderType?: string;
      aspectRatio?: number;
    };
    sprite?: ChessboardSpriteOptions;
  }

  export class Chessboard {
    constructor(element: HTMLElement | null, options?: ChessboardOptions);
    setPosition(fen: string, animated?: boolean): Promise<void>;
    getPosition(): string;
    setOrientation(orientation: 'w' | 'b'): void;
    getOrientation(): 'w' | 'b';
    destroy(): void;
  }
}
