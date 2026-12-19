// MPG-LSD 的单帧研究适配器。编译时从用户提供的源码生成 core.c。
#include <math.h>
#undef M_PI_2
#undef M_PI_4
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core.c"

/** @brief 从标准输入读行优先灰度图，输出作者定义的七列双精度结果。
 * 每帧独立进程，避免上游核心的 exit 中止整个流水线。
 * @return 0 表示成功，非零表示输入、分配或写入失败。
 */
int main(void) {
  int width, height, count;
  if (scanf("%d %d", &width, &height) != 2 || getchar() != '\n' || width <= 0 ||
      height <= 0 || width > INT_MAX / height) {
    return 1;
  }
  size_t size = (size_t)width * height;
  double* gray = calloc(size, sizeof(double));
  if (!gray || fread(gray, sizeof(double), size, stdin) != size) {
    free(gray);
    return 2;
  }
  multiscale_img scales;
  double* lines = lsd(&count, gray, width, height, 0, &scales, 5, 3);
  size_t written = fwrite(lines, 7 * sizeof(double), count, stdout);
  free(lines);
  free(gray);
  for (size_t i = 0; i < scales->scale_num; ++i) {
    free_image_double(scales->img_scales[i]);
  }
  free_multiscale_img(scales);
  return written == (size_t)count ? 0 : 3;
}
