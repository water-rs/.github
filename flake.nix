{
  description = "Shared locked Linux native dependencies for water-rs CI workflows";

  inputs = {
    # Pin stable NixOS (glibc 2.42) rather than rolling nixos-unstable (glibc 2.43+):
    # glibc 2.43+ versions standard libm symbols (acosf/asinf/atan2f/cosh/sinh) that
    # rustup's host-glibc rustc cannot dlopen when loading proc-macro .so crates on Ubuntu 24.04.
    nixpkgs.url = "https://channels.nixos.org/nixos-26.05/nixexprs.tar.xz";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
    in
    {
      packages = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          runtime-fonts-conf = pkgs.makeFontsConf {
            fontDirectories = [
              pkgs.noto-fonts
              pkgs.noto-fonts-cjk-sans
            ];
          };
        }
      );

      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          inherit (pkgs) lib;

          rpathFlags = pkgsList:
            lib.concatMapStringsSep " " (p: "-rpath ${lib.getLib p}/lib") pkgsList;

          desktopLibs = [
            pkgs.alsa-lib
            pkgs.libva
            pkgs.fontconfig
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libepoxy
            pkgs.graphene
            pkgs.libxcb
            pkgs.libx11
            pkgs.cairo
            pkgs.glib
            pkgs.pango
            pkgs.gdk-pixbuf
            pkgs.gtk4
            pkgs.gsettings-desktop-schemas
            pkgs.pipewire
            pkgs.systemdLibs
            pkgs.wayland
            pkgs.wayland-protocols
            pkgs.libxkbcommon
            pkgs.zlib
            pkgs.stdenv.cc.cc.lib
          ];

          desktopRpathLibs = [
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libepoxy
            pkgs.graphene
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.libxcb
            pkgs.libx11
            pkgs.cairo
            pkgs.libva
            pkgs.alsa-lib
            pkgs.pipewire
            pkgs.systemdLibs
            pkgs.fontconfig
            pkgs.glib
            pkgs.pango
            pkgs.gdk-pixbuf
            pkgs.gtk4
            pkgs.zlib
            pkgs.stdenv.cc.cc.lib
          ];

          headlessLibs = [
            pkgs.fontconfig
            pkgs.libva
            pkgs.pipewire
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libxcb
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.zlib
            pkgs.stdenv.cc.cc.lib
          ];

          headlessRpathLibs = [
            pkgs.fontconfig
            pkgs.libva
            pkgs.pipewire
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libxcb
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.zlib
            pkgs.stdenv.cc.cc.lib
          ];

          minimalLibs = [
            pkgs.fontconfig
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.zlib
            pkgs.stdenv.cc.cc.lib
          ];

          minimalRpathLibs = [
            pkgs.fontconfig
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.zlib
            pkgs.stdenv.cc.cc.lib
          ];

          gpuLibs = [
            pkgs.vulkan-loader
            pkgs.vulkan-headers
            pkgs.mesa
            pkgs.libglvnd
          ];

          gpuRpathLibs = [
            pkgs.vulkan-loader
            pkgs.mesa
            pkgs.libglvnd
          ];

          # Rustup's libLLVM.so defines its own DT_RUNPATH ($ORIGIN/../lib), so ld.so
          # ignores the executable's DT_RUNPATH/DT_RPATH when resolving libLLVM.so's
          # DT_NEEDED (libz.so.1). Recording a direct DT_NEEDED via colon-filename
          # syntax (-l:libz.so.1) skips any static libz.a (e.g. from libz-sys) earlier
          # on -L and loads libz.so.1 through the executable's own DT_RUNPATH at
          # startup so ld.so deduplicates libLLVM.so's dependency by DT_SONAME
          # without a global LD_LIBRARY_PATH.
          zlibDirectLinkFlags = "-L ${lib.getLib pkgs.zlib}/lib --no-as-needed -l:libz.so.1 --as-needed";

          fontsConf = self.packages.${system}.runtime-fonts-conf;
          mesaLib = lib.getLib pkgs.mesa;
          icdArch = if pkgs.stdenv.hostPlatform.isx86_64 then "x86_64" else "aarch64";
          lavapipeIcd = "${mesaLib}/share/vulkan/icd.d/lvp_icd.${icdArch}.json";
          eglVendorDir = "${mesaLib}/share/glvnd/egl_vendor.d";
          gtkDataDirs = lib.concatStringsSep ":" [
            "${pkgs.gtk4}/share/gsettings-schemas/${pkgs.gtk4.name}"
            "${pkgs.gsettings-desktop-schemas}/share/gsettings-schemas/${pkgs.gsettings-desktop-schemas.name}"
          ];
        in
        {
          default = pkgs.mkShell {
            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.nasm
              pkgs.spirv-tools
              pkgs.fontconfig.bin
            ];
            buildInputs = desktopLibs ++ gpuLibs;
            LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
            FONTCONFIG_FILE = "${fontsConf}";
            VK_DRIVER_FILES = lavapipeIcd;
            VK_ICD_FILENAMES = lavapipeIcd;
            __EGL_VENDOR_LIBRARY_DIRS = eglVendorDir;
            LIBGL_DRIVERS_PATH = "${mesaLib}/lib/dri";
            GTK_NIX_XDG_DATA_DIRS = gtkDataDirs;
            WGPU_BACKEND = "vulkan";
            GALLIUM_OVERRIDE_CPU_CAPS = "avx";
            WATER_HYDROLYSIS_FORCE_SOFTWARE_GPU_ADAPTER = "1";
            NIX_LDFLAGS = "${zlibDirectLinkFlags} ${rpathFlags (desktopRpathLibs ++ gpuRpathLibs)}";
          };

          desktop = pkgs.mkShell {
            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.nasm
              pkgs.spirv-tools
              pkgs.fontconfig.bin
            ];
            buildInputs = desktopLibs;
            GTK_NIX_XDG_DATA_DIRS = gtkDataDirs;
            WATERUI_NIX_RPATH_LDFLAGS = "${zlibDirectLinkFlags} ${rpathFlags desktopRpathLibs}";
          };

          headless = pkgs.mkShell {
            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.spirv-tools
              pkgs.fontconfig.bin
            ];
            buildInputs = headlessLibs;
            WATERUI_NIX_RPATH_LDFLAGS = "${zlibDirectLinkFlags} ${rpathFlags headlessRpathLibs}";
          };

          minimal = pkgs.mkShell {
            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.fontconfig.bin
            ];
            buildInputs = minimalLibs;
            WATERUI_NIX_RPATH_LDFLAGS = "${zlibDirectLinkFlags} ${rpathFlags minimalRpathLibs}";
          };

          gpu = pkgs.mkShell {
            nativeBuildInputs = [ pkgs.pkg-config ];
            buildInputs = gpuLibs;
            WATERUI_NIX_MESA_LIB = "${mesaLib}";
            WATERUI_NIX_RPATH_LDFLAGS = rpathFlags gpuRpathLibs;
            WGPU_BACKEND = "vulkan";
            GALLIUM_OVERRIDE_CPU_CAPS = "avx";
          };

          extra-valgrind = pkgs.mkShellNoCC {
            packages = [ pkgs.valgrind ];
          };

          extra-freetype = pkgs.mkShell {
            nativeBuildInputs = [ pkgs.pkg-config ];
            buildInputs = [ pkgs.freetype ];
            WATERUI_NIX_RPATH_LDFLAGS = rpathFlags [ pkgs.freetype ];
          };

          extra-libclang = pkgs.mkShellNoCC {
            packages = [ pkgs.llvmPackages.libclang.lib ];
            LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
          };

          extra-xvfb = pkgs.mkShellNoCC {
            packages = [
              pkgs.xvfb-run
              pkgs.xorg-server
              pkgs.xauth
            ];
          };

          extra-openssl = pkgs.mkShell {
            nativeBuildInputs = [ pkgs.pkg-config ];
            buildInputs = [ pkgs.openssl ];
            WATERUI_NIX_RPATH_LDFLAGS = rpathFlags [ pkgs.openssl ];
          };

          extra-libcxx = pkgs.mkShell {
            buildInputs = [ pkgs.llvmPackages.libcxx ];
            WATERUI_NIX_RPATH_LDFLAGS = rpathFlags [ pkgs.llvmPackages.libcxx ];
          };
        }
      );
    };
}
