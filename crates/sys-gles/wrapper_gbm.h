/* SPDX-License-Identifier: LicenseRef-Proprietary */

/*
 * libgbm 中 GLES provider 用到的两个入口，按 Mesa <gbm.h> 的原型声明。
 *
 * 只有专有 Mali 驱动的无头路径需要 GBM；系统上不一定装了 gbm 的开发头文件，所以
 * 这里只声明这两个原型，库本身在运行时按 SONAME 打开。
 */
struct gbm_device;

struct gbm_device *gbm_create_device(int fd);
void gbm_device_destroy(struct gbm_device *gbm);
