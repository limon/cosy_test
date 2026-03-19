{
  description = "Development environment for running CosyVoice on NixOS";

  inputs = {
    nixpkgs.url = "nixpkgs";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
    in {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          bashInteractive
          ffmpeg
          git
          gcc
          gnumake
          pkg-config
          sox
          uv
          wget
          python311
        ];

        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
          pkgs.alsa-lib
          pkgs.ffmpeg
          pkgs.glib
          pkgs.libsndfile
          pkgs.stdenv.cc.cc.lib
          pkgs.zlib
        ];

        shellHook = ''
          export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
          export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
          export PIP_DISABLE_PIP_VERSION_CHECK=1
          export HF_HOME="$PWD/.cache/huggingface"
          export MODELSCOPE_CACHE="$PWD/.cache/modelscope"
          export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
          if [ -x .venv/bin/python ] && ! .venv/bin/python -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)'; then
            rm -rf .venv
          fi
          if [ ! -d .venv ]; then
            python -m venv .venv
          fi
          . .venv/bin/activate
        '';
      };
    };
}
