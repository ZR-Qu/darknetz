#ifndef SHORTCUT_LAYER_TA_H
#define SHORTCUT_LAYER_TA_H

#include "darknet_TA.h"
#include "network_TA.h"

layer_TA make_shortcut_layer_TA_new(int batch, int index, int w, int h, int c,
                                    int w2, int h2, int c2,
                                    ACTIVATION_TA activation,
                                    float alpha, float beta);
void forward_shortcut_layer_TA(const layer_TA l, network_TA net);
void backward_shortcut_layer_TA(const layer_TA l, network_TA net);

#endif
