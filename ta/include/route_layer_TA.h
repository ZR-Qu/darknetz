#ifndef ROUTE_LAYER_TA_H
#define ROUTE_LAYER_TA_H

#include "darknet_TA.h"
#include "network_TA.h"

layer_TA make_route_layer_TA_new(int batch, int n, int *input_layers, int *input_sizes);
void forward_route_layer_TA(const layer_TA l, network_TA net);
void backward_route_layer_TA(const layer_TA l, network_TA net);

#endif
