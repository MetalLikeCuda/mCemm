#include "modules/mCemm/mCemm.h"
#include "modules/update/update.h"
#include <string.h>

#define VERSION "v0.1"

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    NSError *err = nil;

    const char *arg1 = argc > 1 ? argv[1] : NULL;
    if (arg1) {
      if (strcmp(arg1, "-update") == 0) {
        char *latest_version = fetch_latest_version();
        if (latest_version) {
          int comparison = compare_versions(VERSION, latest_version);
          if (comparison < 0) {
            printf("Update available. Latest: %s (Current: %s)\n",
                   latest_version, VERSION);
            char clone_command[512];
            sprintf(clone_command,
                    "git clone --depth 1 --branch %s "
                    "https://github.com/MetalLikeCuda/gpumkat.git "
                    "mCemm_update",
                    latest_version);
            if (system(clone_command) == 0) {
              if (chdir("mCemm_update") != 0) {
                perror("chdir() to 'mCemm_update' failed");
                system("rm -rf mCemm_update");
                free(latest_version);
                return 1;
              }
              if (system("sudo sh install.sh") == 0) {
                printf("Update successful. Please restart gpumkat.\n");
                chdir("..");
                system("rm -rf mCemm_update");
                free(latest_version);
                return 0;
              }
              printf("Installation failed.\n");
              chdir("..");
              system("rm -rf mCemm_update");
            } else {
              printf("Clone failed. Check internet connection or "
                     "repository access.\n");
            }
          } else {
            printf("Already running latest version (%s).\n", VERSION);
          }
          free(latest_version);
        } else {
          printf("Update check failed. Check internet connection.\n");
        }
        return 0;
      } else if (strcmp(arg1, "--version") == 0) {
        printf("Version: %s\n", VERSION);
        return 0;
      } else if (strcmp(arg1, "-help") == 0) {
        printf("Usage: mCemm <path_to_config_file>\n");
        printf("Options:\n");
        printf("-update: Check for and download the latest version\n");
        printf("--version: Display version information\n");
        printf("-help: Display this help message\n");
        return 0;
      }
    }

    NSString *configPath = arg1 && arg1[0] != '-'
                               ? [NSString stringWithUTF8String:arg1]
                               : @"config.json";
    NSData *data = [NSData dataWithContentsOfFile:configPath];
    if (!data) {
      printf("Error: cannot read %s\n", configPath.UTF8String);
      return 1;
    }
    NSDictionary *json = [NSJSONSerialization JSONObjectWithData:data
                                                         options:0
                                                           error:&err];

    if (!json) {
      printf("Error parsing config.json: %s\n",
             [err.localizedDescription UTF8String]);
      return 1;
    }

    NSString *outputPath = json[@"output"] ?: @"gemm_shaders.metal";
    NSDictionary *defaultsDict = json[@"defaults"] ?: @{};
    NSDictionary *matrix = json[@"matrix"];
    NSArray *kernelOverrides = json[@"kernels"];

    // Build configs keyed by "dtype|transpose"
    NSMutableDictionary *configMap = [NSMutableDictionary dictionary];

    for (NSString *dt in matrix[@"dtype"]) {
      for (NSString *tr in matrix[@"transpose"]) {
        NSString *key = [NSString stringWithFormat:@"%@|%@", dt, tr];
        configMap[key] = MakeConfig(dt, tr, defaultsDict);
      }
    }

    for (NSDictionary *override in kernelOverrides) {
      NSString *dt = override[@"dtype"];
      NSString *tr = override[@"transpose"];
      NSString *key = [NSString stringWithFormat:@"%@|%@", dt, tr];
      GEMMKernelConfig *c = configMap[key];
      if (!c) {
        c = MakeConfig(dt, tr, defaultsDict);
      }
      ApplyDictToConfig(c, override);
      configMap[key] = c;
    }

    NSArray *configs = [configMap allValues];
    [configs enumerateObjectsUsingBlock:^(GEMMKernelConfig *c, NSUInteger idx,
                                          BOOL *stop) {
      printf("  [%lu] %s\n", (unsigned long)idx,
             [GEMMKernelGenerator functionNameForConfig:c].UTF8String);
    }];

    NSString *source = [GEMMKernelGenerator libraryForConfigs:configs];
    [source writeToFile:outputPath
             atomically:YES
               encoding:NSUTF8StringEncoding
                  error:&err];

    printf("Generated %lu kernel(s) -> %s\n", (unsigned long)configs.count,
           outputPath.UTF8String);
  }
  return 0;
}
