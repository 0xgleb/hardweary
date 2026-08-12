{ mkRustPackages }:

# The crane build for this project. `extraSrcDirs` names directories the build
# or tests read but Cargo does not consider sources -- here, the golden
# reference cases the numerical tests check against.

mkRustPackages {
  root = ./.;
  pname = "hardweary";
  version = "0.1.0";
  extraSrcDirs = [ "fixtures" ];
}
