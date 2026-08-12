{
  description = "Rust project scaffold: devenv shell, crane builds, GitButler stacks, and CI";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    flake-utils.url = "github:numtide/flake-utils";

    git-hooks.url = "github:cachix/git-hooks.nix";
    git-hooks.inputs.nixpkgs.follows = "nixpkgs";

    devenv.url = "github:cachix/devenv";
    devenv.inputs = {
      nixpkgs.follows = "nixpkgs";
      git-hooks.follows = "git-hooks";
    };

    rust-overlay.url = "github:oxalica/rust-overlay";
    rust-overlay.inputs.nixpkgs.follows = "nixpkgs";

    crane.url = "github:ipetkov/crane";

    # The GitButler CLI (`but`) and its agent skill, shared across repos.
    but-nix.url = "github:dataclique/but.nix";
    but-nix.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      git-hooks,
      rust-overlay,
      crane,
      but-nix,
      ...
    }@inputs:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        };

        rustToolchain = pkgs.rust-bin.stable.latest.default;
        craneLib = (crane.mkLib pkgs).overrideToolchain rustToolchain;
        butLib = but-nix.lib.${system};

        lib = import ./nix/lib.nix {
          inherit
            pkgs
            rustToolchain
            craneLib
            butLib
            inputs
            ;
        };

        rustPkgs = import ./rust.nix { inherit (lib) mkRustPackages; };
      in
      {
        inherit lib;

        devShells.default = lib.mkDevShell { };

        packages = {
          default = rustPkgs.package;
          hardweary = rustPkgs.package;
          inherit (butLib) pr-stack-footer;
        };

        # The CI workflow builds these by name.
        checks = {
          cargo-test = rustPkgs.test;
          cargo-clippy = rustPkgs.clippy;

          git-hooks = git-hooks.lib.${system}.run {
            src = self;
            hooks = lib.hooksForChecks;
          };
        };
      }
    );

  nixConfig = {
    extra-substituters = [
      "https://devenv.cachix.org"
      "https://nix-community.cachix.org"
    ];
    extra-trusted-public-keys = [
      "devenv.cachix.org-1:w1cLUi8dv3hnoSPGAuibQv+f9TZLr6cv/Hm9XgU50cw="
      "nix-community.cachix.org-1:mB9FSh9qf2dCimDSUo8Zy7bkq5CX+/rkCWyvRCYg3Fs="
    ];
  };
}
